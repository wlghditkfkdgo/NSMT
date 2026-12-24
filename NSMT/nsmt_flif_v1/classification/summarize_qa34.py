"""MODI 2026-12-24 (qa34 / C-i; pre-registered in docs/MODI_PROJECT_LOG.md): the registered reading of causal_diag_qa34.py rows. Standard
library only. Test-time interventions on fixed checkpoints: the readings describe how the stored models respond, not what a model trained
with a causal mask would do and not a task contribution.

Inputs: results/flif-v1-qa34/rows/<task>_<model>_seed<s>.json, exactly the 20 keys (tasks mb / shd, models F / D, seeds 42 / 7 / 2026 /
123 / 1024). Fail-closed (no reading at all; Codex BW P1-7): a missing / extra row file, duplicate JSON keys or NaN / Infinity, a field
set or type other than the registered schema at any nesting level, a number outside its range, a smoke row, an evaluation commit other
than the registration tag, a weight / config sha256 other than the pinned precheck file, a stored directory / commit / metric other
than the stored RESULT rows read here independently (summarize_qa16.load_stored for MIT-BIH, the pinned SHD raw.txt), a backend other
than the registered one, a gate set other than the registered one or a gate not True, a gated quantity that contradicts its gate (D's
permutation invariance, the causal-suffix prefix, flips of full against itself), accuracy != correct / n, the full condition not equal
to plain or not reproducing the stored metric, masks / permutations / donor pairing other than the registered ones (structure checks and
pinned canonical sha256).

Primary metric: MIT-BIH macro-F1 (accuracy reported), SHD accuracy as an exact count k / 2,264 (macro-F1 reported). d = 100 x (metric_A -
metric_B) %p per seed; the 5-seed rule: |mean d| >= 0.5 %p and the same sign in >= 4 of 5 seeds. MIT-BIH means within 1e-9 of the
threshold are withheld (SHD means are exact fractions).
  J1 (task x model) causal - full: 'drop shown' / 'rise shown' / 'not shown'
  J2 (task x model) causal - mean of the three prespecified matched random masks: 'causal lower shown' / 'causal higher shown' /
      'not shown'
  cell label (Codex BW P1-1; observations, not mechanisms): J1 drop + J2 lower -> 'greater drop under causal than matched random
      masking'; J1 drop + J2 not shown -> 'causal drop shown, selectivity not shown'; J1 drop + J2 higher -> 'causal less harmful than
      matched random masking'; J1 rise -> 'causal mask raised the metric'; J1 not shown -> 'causal metric effect not shown'
  J4 (task) F's predecessor-permutation query change: v_s = mean over the registered positions of the sample-mean R_q; 'shown' if v_s >=
      0.05 in 5 / 5 seeds (D's invariance gates pass by the fail-closed rule), else 'not shown' (values within 1e-12 of 0.05 withheld);
      a prespecified demonstration of query order sensitivity, not a task effect
  report only: mean(random) - full under the same rule (Codex BW P1-1), per-draw causal - rand_r and rand_r - full, leave-one-draw-out
      J2 means (Codex BW P2-2), F - D of the J1 deltas, prediction flips, firing and spike flips, future score / diagonal / current
      shares, suffix replacement with the changed-token counts, the adjacent swap, R_q quantiles, query norms, R_q against the
      between-sample reference.
Predictions (results/flif-v1-qa34/predictions_qa34.md, written 2026-12-24 10:58:24 KST before any qa34 code or output) are scored here
per registered unit (cell / task / checkpoint; Codex BW P2-13): 'right' / 'wrong' / 'withheld'; P4 is a prerequisite (not scored).
usage (classification folder): python -I -B summarize_qa34.py                (registered: HEAD = the tag, clean code, default paths)
                               python -I -B summarize_qa34.py --no-git --rows DIR --out DIR --expect-sha SHA   (tests only)
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
REG_TAG = 'exp/nsmt-flif-neo-20261224-qa34-prereg'
RES = os.path.join(HERE, 'results')
ROWS = os.path.join(RES, 'flif-v1-qa34', 'rows')
OUT = os.path.join(RES, 'flif-v1-qa34')
PRECHECK = os.path.join(RES, 'flif-v1-qa34', 'ckpt_sha_precheck.json')
PRECHECK_PIN = '1ac00513f61d22381907ad512ba6e755dfe9e2c02565f3684c0e58678af0dbd4'
SHD_RAW = os.path.join(RES, 'flif-v1-shd-qa30', 'raw.txt')
SHD_RAW_SHA256 = '2da96542e1ea190d3c27f38b8656d64387b30fa74c56faaef4e6a4bc1f722cb2'
SHD_SHA = '72a795f44'
SEEDS = (42, 7, 2026, 123, 1024)
TASKS, MODELS = ('mb', 'shd'), ('F', 'D')
NTOK = {'mb': 11, 'shd': 100}
NTEST = {'mb': 32833, 'shd': 2264}
T_H = 4
CUTS = {'mb': (3, 6, 9), 'shd': (25, 50, 75)}
POS = {'mb': (3, 6, 9, 10), 'shd': (25, 50, 75, 99)}
CONDS = ('full', 'causal', 'rand0', 'rand1', 'rand2')
MB_COND = {'F': 'rd_pop_lif_memd', 'D': 'spkall_lif'}
THR, NEED, RQ_THR = 0.5, 4, 0.05
TOL_F1, TOL_B, TOL_DINV = 1e-6, 1e-9, 1e-5
# canonical sha256 of json.dumps(x, sort_keys=True, separators=(',', ':')) of the registered masks / permutation indices, and the donor
# pairing hash, per task (Codex BW P2-8; from the smoke rows of the same generator, every checkpoint of a task shares them)
PIN = {'mb': dict(masks='bf3883d18644099e57011eaf23d46c699e5d3c54bb37190f87c5f8616ac3914f',
                  perm_index='7fe3fd590178639ed99ab3d7d7ce20b457cf6d863b5a0d26d7dacf71f7671689',
                  donor='6366478d23840fa9482468682e6a7b09b45587970f3923b565c786e74591757c'),
       'shd': dict(masks='a12ba97f58cfe23638d273d6356b79b41d0d07b3abcfaf4befdf2d36e3c4e02e',
                   perm_index='d0f7a054ab3ccddf7d23e64f3bda280c0367ef872cff301d7d7bd71fdc501cfb',
                   donor='b31db7e6d0bcc14a01e42678b60c17446e76eea32fcee5800c2bf43a0d5baf76')}
BACKEND = dict(cudnn_deterministic=True, cudnn_benchmark=False, cudnn_now=True, benchmark_now=False, cublas=':16:8',
               torch='1.12.0+cu113', gpu='NVIDIA RTX A6000', deterministic_algorithms=False)


def stop(msg):
    raise SystemExit(f'STOP (summarize_qa34): {msg}')


def git(*args):
    r = subprocess.run(['git', '-C', HERE, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def canon(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def gate_keys(task, mdl):
    g = {'plain_eq_full', 'qkv_same_masks', 'rows_full', 'metric_repro', 'state_same'}
    if task == 'shd':
        g |= {'test_probs_sha256', 'shd_macro_f1'}
    for c in CUTS[task]:
        g |= {f'suffix{c}_causal_prefix_Z', f'suffix{c}_causal_prefix_S', f'suffix{c}_causal_prefix_B', f'suffix{c}_prefix_q',
              f'suffix{c}_prefix_kv'}
    for kd in ('perm', 'swap'):
        for d in POS[task]:
            g.add(f'{kd}{d}_kv')
            if mdl == 'D':
                g |= {f'{kd}{d}_D_{x}' for x in ('q', 'Z', 'qall', 'Zall', 'SB', 'pred')}
    return g


# ---------------------------------------------------------------------------------------------------------- stored references
def stored_refs():
    """the stored RESULT rows, read here (not from the evaluated rows): key -> (dir, commit, {metric: float})"""
    sp = importlib.util.spec_from_file_location('summarize_qa16_ro', os.path.join(HERE, '..', 'forecasting', 'summarize_qa16.py'))
    S16 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(S16)
    ref = {}
    for m, k in (('F', 'F0'), ('D', 'D0')):
        rows = S16.load_stored(RES, k)
        for s in SEEDS:
            d = rows[str(s)]
            if d['cond'] != MB_COND[m] or d['pe'] != '0' or d['val'] != '0' or d['n_test'] != str(NTEST['mb']):
                stop(f'stored MIT-BIH {m} {s}: unexpected row')
            ref[f'mb:{m}:{s}'] = (d['dir'], d['sha'], dict(f1=float(d['f1']), acc=float(d['overall_acc'])))
    if sha_file(SHD_RAW) != SHD_RAW_SHA256:
        stop('flif-v1-shd-qa30/raw.txt differs from the pinned content')
    got = {}
    for ln in open(SHD_RAW):
        t = ln.split()
        if not t or t[0] != 'RESULT':
            continue
        r = dict(x.split('=', 1) for x in t[1:])
        if r.get('cond') in MODELS and r.get('pe') == '0' and r.get('seed') in {str(s) for s in SEEDS}:
            k = f'shd:{r["cond"]}:{r["seed"]}'
            if k in got:
                stop(f'stored SHD {k}: two rows')
            if r['sha'] != SHD_SHA or r['epochs'] != '50' or r['n'] != str(NTEST['shd']):
                stop(f'stored SHD {k}: unexpected row')
            got[k] = (r['dir'], r['sha'], dict(acc=float(r['acc']), macro_f1=float(r['macro_f1'])))
    if len(got) != 10:
        stop(f'stored SHD rows: {len(got)} (want 10)')
    ref.update(got)
    return ref


# ---------------------------------------------------------------------------------------------------------- schema
def _dup_hook(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            stop(f'duplicate JSON key {k!r}')
        d[k] = v
    return d


def _no_const(x):
    stop(f'non-finite JSON constant {x}')


def read_json(p):
    with open(p) as f:
        return json.load(f, object_pairs_hook=_dup_hook, parse_constant=_no_const)


def isnum(x):
    return type(x) is float and math.isfinite(x)


def isint(x):
    return type(x) is int


def need(ok, where):
    if not ok:
        stop(f'schema / range: {where}')


def fl(x, where, lo=0., hi=None, none=False):
    """a finite float in [lo, hi] (hi None = no upper bound); None allowed only if none=True"""
    if x is None and none:
        return
    need(isnum(x) and x >= lo and (hi is None or x <= hi), f'{where} = {x!r}')


def it(x, where, lo=0, hi=None):
    need(isint(x) and x >= lo and (hi is None or x <= hi), f'{where} = {x!r}')


def keys(d, want, where):
    need(type(d) is dict and set(d) == set(want), f'{where} fields {sorted(set(d) ^ set(want)) if type(d) is dict else type(d)}')


def hexs(x, n, where):
    need(type(x) is str and len(x) == n and all(c in '0123456789abcdef' for c in x), f'{where} not a {n}-hex string')


def qst(q, n, where):
    keys(q, ('mean', 'median', 'p10', 'p90', 'frac_ge_005', 'max', 'min', 'zero_count', 'n'), where)
    for k in ('mean', 'median', 'p10', 'p90', 'max', 'min'):
        fl(q[k], f'{where}.{k}')
    fl(q['frac_ge_005'], f'{where}.frac_ge_005', hi=1.)
    it(q['zero_count'], f'{where}.zero_count', hi=n)
    need(q['n'] == n, f'{where}.n = {q["n"]} (want {n})')
    e = 1e-12 * (1. + abs(q['max']))                     # the float mean of equal values may differ from them by rounding
    need(q['min'] <= q['p10'] <= q['median'] <= q['p90'] <= q['max'] and q['min'] - e <= q['mean'] <= q['max'] + e, f'{where} quantile order')


ROW_KEYS = ('key', 'task', 'model', 'seed', 'cond', 'stored_dir', 'stored_sha', 'ckpt_sha256', 'config_sha256', 'eval_sha', 'backend',
            'smoke', 'n', 'N', 'stored_metric', 'metrics', 'repro', 'pred_flip', 'pred_rule_vs_argmax', 'firing', 'future_score_share',
            'diag_score_share', 'future_offdiag_score_share', 'future_pair_fraction', 'future_current_share', 'suffix', 'perm', 'masks',
            'perm_index', 'donor_sha256', 'gates', 'time_s', 'state_sha256_before', 'state_sha256_after', 'peak_mem_GiB')


def check_row(r, t, m, s, expect_sha, pc, ref):
    k = f'{t}:{m}:{s}'
    n, N = NTEST[t], NTOK[t]
    keys(r, ROW_KEYS, k)
    need((r['key'], r['task'], r['model'], r['seed']) == (k, t, m, s) and isint(r['seed']), f'{k}: key fields')
    need(r['smoke'] is False and r['n'] == n and r['N'] == N and isint(r['n']) and isint(r['N']), f'{k}: smoke / n / N')
    need(r['cond'] == (MB_COND[m] if t == 'mb' else f'{m}_pe0'), f'{k}: cond {r["cond"]}')
    need(r['eval_sha'] == expect_sha, f'{k}: evaluation commit {r["eval_sha"]} is not the registration {expect_sha}')
    need((r['ckpt_sha256'], r['config_sha256']) == (pc[k]['ckpt'], pc[k]['config']), f'{k}: weights / config sha256 differ from the precheck')
    sd, ss, sm = ref[k]
    need(r['stored_dir'] == sd == pc[k]['dir'] and r['stored_sha'] == ss, f'{k}: stored directory / commit')
    need(r['stored_metric'] == sm, f'{k}: stored_metric differs from the stored RESULT row')
    need(r['backend'] == BACKEND, f'{k}: backend {r["backend"]}')
    hexs(r['state_sha256_before'], 64, f'{k}.state_sha256_before')
    need(r['state_sha256_before'] == r['state_sha256_after'], f'{k}: model state changed')
    fl(r['time_s'], f'{k}.time_s'); fl(r['peak_mem_GiB'], f'{k}.peak_mem_GiB')
    # gates
    g = r['gates']
    need(type(g) is dict and set(g) == gate_keys(t, m) and all(v is True for v in g.values()),
         f'{k}: gates {sorted(set(g) ^ gate_keys(t, m))[:4] if type(g) is dict else g} / not all True')
    # metrics
    met = r['metrics']
    keys(met, ('plain',) + CONDS, f'{k}.metrics')
    mk = ('f1', 'acc', 'correct', 'n') if t == 'mb' else ('acc', 'macro_f1', 'correct', 'n')
    for c, v in met.items():
        keys(v, mk, f'{k}.metrics.{c}')
        need(v['n'] == n and isint(v['n']), f'{k}.metrics.{c}.n')
        it(v['correct'], f'{k}.metrics.{c}.correct', hi=n)
        for x in set(mk) - {'correct', 'n'}:
            fl(v[x], f'{k}.metrics.{c}.{x}', hi=1.)
        need(v['acc'] == v['correct'] / n, f'{k}.metrics.{c}: acc != correct / n')
    need(met['plain'] == met['full'], f'{k}: full differs from plain')
    if t == 'mb':
        need(r['repro'] is None, f'{k}.repro')
        need(abs(met['full']['f1'] - sm['f1']) <= TOL_F1 and abs(met['full']['acc'] - sm['acc']) <= TOL_F1, f'{k}: full does not reproduce the stored metric')
    else:
        need(met['full']['correct'] == round(sm['acc'] * n) and abs(met['full']['acc'] - sm['acc']) <= 5e-7 + 1e-12
             and abs(met['full']['macro_f1'] - sm['macro_f1']) <= 5e-7 + 1e-12, f'{k}: full does not reproduce the stored accuracy / macro-F1')
        rp = r['repro']
        keys(rp, ('P_max_abs', 'argmax_mismatch', 'test_probs_sha256', 'macro_f1_absdiff'), f'{k}.repro')
        fl(rp['P_max_abs'], f'{k}.repro.P_max_abs', hi=1e-6)
        need(rp['argmax_mismatch'] == 0 and isint(rp['argmax_mismatch']), f'{k}.repro.argmax_mismatch')
        need(rp['test_probs_sha256'] == pc[k]['test_probs'], f'{k}.repro.test_probs_sha256')
        fl(rp['macro_f1_absdiff'], f'{k}.repro.macro_f1_absdiff', hi=5e-7 + 1e-12)
    # flips and firing
    keys(r['pred_flip'], CONDS, f'{k}.pred_flip')
    for c in CONDS:
        it(r['pred_flip'][c], f'{k}.pred_flip.{c}', hi=n)
    need(r['pred_flip']['full'] == 0, f'{k}: full flips against itself')
    keys(r['pred_rule_vs_argmax'], ('plain',) + CONDS, f'{k}.pred_rule_vs_argmax')
    for c, v in r['pred_rule_vs_argmax'].items():
        it(v, f'{k}.pred_rule_vs_argmax.{c}', hi=n)
    keys(r['firing'], CONDS, f'{k}.firing')
    for c, v in r['firing'].items():
        keys(v, ('attn', 'block', 'attn_flip', 'block_flip'), f'{k}.firing.{c}')
        for x in v:
            fl(v[x], f'{k}.firing.{c}.{x}', hi=1.)
    need(r['firing']['full']['attn_flip'] == 0. and r['firing']['full']['block_flip'] == 0., f'{k}: full spike flips against itself')
    # shares (Codex BW P2-11)
    for x in ('future_score_share', 'diag_score_share', 'future_offdiag_score_share'):
        fl(r[x], f'{k}.{x}', hi=1.)
    need(r['future_pair_fraction'] == (N - 1) / (2 * N), f'{k}.future_pair_fraction')
    cs = r['future_current_share']
    keys(cs, ('pooled', 'nonzero_row_mean', 'rows_total', 'rows_used', 'zero_row_fraction'), f'{k}.future_current_share')
    fl(cs['pooled'], f'{k}.fcs.pooled', hi=1.); fl(cs['nonzero_row_mean'], f'{k}.fcs.nonzero_row_mean', hi=1.)
    need(cs['rows_total'] == T_H * n * N and isint(cs['rows_total']), f'{k}.fcs.rows_total')
    it(cs['rows_used'], f'{k}.fcs.rows_used', lo=1, hi=cs['rows_total'])
    fl(cs['zero_row_fraction'], f'{k}.fcs.zero_row_fraction', hi=1.)
    need(abs(cs['zero_row_fraction'] - (1. - cs['rows_used'] / cs['rows_total'])) <= 1e-12, f'{k}.fcs.zero_row_fraction consistency')
    # suffix (Codex BW P2-3 / P2-9)
    suf = r['suffix']
    keys(suf, [f'{c}_{mo}' for c in CUTS[t] for mo in ('full', 'causal')], f'{k}.suffix')
    for c in CUTS[t]:
        for mo in ('full', 'causal'):
            u, w = suf[f'{c}_{mo}'], f'{k}.suffix.{c}_{mo}'
            keys(u, ('z_rel', 'z_maxabs', 'z_max', 'attn_flip', 'block_flip', 'pred_flip', 'changed_sample_frac', 'changed_token_frac',
                     'orig_nonzero_suffix_mean', 'donor_nonzero_suffix_mean', 'kv_changed_sample_frac'), w)
            fl(u['z_rel'], f'{w}.z_rel', none=True); fl(u['z_maxabs'], f'{w}.z_maxabs'); fl(u['z_max'], f'{w}.z_max')
            for x in ('attn_flip', 'block_flip', 'pred_flip', 'changed_sample_frac', 'kv_changed_sample_frac'):
                fl(u[x], f'{w}.{x}', hi=1.)
            fl(u['changed_token_frac'], f'{w}.changed_token_frac', hi=(N - c) / N + 1e-12)
            fl(u['orig_nonzero_suffix_mean'], f'{w}.orig_nonzero', hi=N - c); fl(u['donor_nonzero_suffix_mean'], f'{w}.donor_nonzero', hi=N - c)
            if mo == 'causal':
                need(u['z_maxabs'] == 0. and u['attn_flip'] == 0. and u['block_flip'] == 0. and u['z_rel'] in (0., None),
                     f'{w}: the causal prefix changed (gate contradiction)')
        need(suf[f'{c}_full']['changed_sample_frac'] == suf[f'{c}_causal']['changed_sample_frac']
             and suf[f'{c}_full']['changed_token_frac'] == suf[f'{c}_causal']['changed_token_frac'], f'{k}: suffix token counts differ by mask')
    # predecessor permutation / swap (Codex BW P2-10 / P2-12)
    per = r['perm']
    keys(per, [f'{kd}{d}' for kd in ('perm', 'swap') for d in POS[t]], f'{k}.perm')
    for kd in ('perm', 'swap'):
        for d in POS[t]:
            u, w = per[f'{kd}{d}'], f'{k}.perm.{kd}{d}'
            keys(u, ('rq', 'rq_other', 'z_rel', 'q_norm', 'dq_abs', 'attn_flip', 'block_flip', 'pred_flip', 'changed_sample_frac',
                     'changed_token_frac', 'last_nonzero_pred_dist', 'swap_identical_frac', 'D_z_all_maxabs'), w)
            for x in ('rq', 'rq_other', 'z_rel', 'q_norm', 'dq_abs'):
                qst(u[x], n, f'{w}.{x}')
            for x in ('attn_flip', 'block_flip', 'pred_flip', 'changed_sample_frac'):
                fl(u[x], f'{w}.{x}', hi=1.)
            fl(u['changed_token_frac'], f'{w}.changed_token_frac', hi=d / N + 1e-12)
            dd = u['last_nonzero_pred_dist']
            keys(dd, ('before_mean', 'after_mean', 'n_defined'), f'{w}.last_nonzero_pred_dist')
            it(dd['n_defined'], f'{w}.n_defined', hi=n)
            fl(dd['before_mean'], f'{w}.before_mean', lo=1., hi=d, none=dd['n_defined'] == 0)
            fl(dd['after_mean'], f'{w}.after_mean', lo=1., hi=d, none=dd['n_defined'] == 0)
            if kd == 'swap':
                fl(u['swap_identical_frac'], f'{w}.swap_identical_frac', hi=1.)
            else:
                need(u['swap_identical_frac'] is None, f'{w}.swap_identical_frac')
            if m == 'D':
                fl(u['D_z_all_maxabs'], f'{w}.D_z_all_maxabs')
                need(u['rq']['max'] == 0. and u['z_rel']['max'] <= TOL_DINV and u['pred_flip'] == 0. and u['attn_flip'] == 0.
                     and u['block_flip'] == 0., f'{w}: D changed under the reorder (gate contradiction)')
            else:
                need(u['D_z_all_maxabs'] is None, f'{w}.D_z_all_maxabs')
    # registered masks / permutations / donor (Codex BW P2-8)
    M = r['masks']
    keys(M, ('rand0', 'rand1', 'rand2'), f'{k}.masks')
    for c, A in M.items():
        need(type(A) is list and len(A) == N and all(type(row) is list and len(row) == N and all(type(x) is int and x in (0, 1) for x in row)
                                                    for row in A), f'{k}.masks.{c}: an N x N 0 / 1 integer matrix')
        need([sum(row) for row in A] == [i + 1 for i in range(N)] and all(A[i][i] == 1 for i in range(N)), f'{k}.masks.{c}: row counts / diagonal')
        need(A != [[1 if j <= i else 0 for j in range(N)] for i in range(N)], f'{k}.masks.{c}: equal to the causal mask')
    need(M['rand0'] != M['rand1'] and M['rand0'] != M['rand2'] and M['rand1'] != M['rand2'], f'{k}.masks: repeated draws')
    need(canon(M) == PIN[t]['masks'], f'{k}.masks: not the registered masks')
    P = r['perm_index']
    keys(P, [f'{kd}{d}' for kd in ('perm', 'swap') for d in POS[t]], f'{k}.perm_index')
    for d in POS[t]:
        a, b = P[f'perm{d}'], P[f'swap{d}']
        need(type(a) is list and len(a) == N and all(type(x) is int for x in a) and sorted(a[:d]) == list(range(d))
             and all(a[i] != i for i in range(d)) and a[d:] == list(range(d, N)), f'{k}.perm_index.perm{d}: not a prefix derangement')
        sw = list(range(N)); sw[d - 2], sw[d - 1] = d - 1, d - 2
        need(b == sw, f'{k}.perm_index.swap{d}: not the adjacent swap')
    need(canon(P) == PIN[t]['perm_index'], f'{k}.perm_index: not the registered permutations')
    need(r['donor_sha256'] == PIN[t]['donor'], f'{k}.donor_sha256: not the registered pairing')


def load(rows_dir, expect_sha, precheck, ref):
    names = sorted(os.listdir(rows_dir)) if os.path.isdir(rows_dir) else []
    want = {f'{t}_{m}_seed{s}.json': (t, m, s) for t in TASKS for m in MODELS for s in SEEDS}
    if set(names) != set(want):
        stop(f'row files: missing {sorted(set(want) - set(names))[:4]}, extra {sorted(set(names) - set(want))[:4]}')
    R = {}
    for nm, (t, m, s) in want.items():
        p = os.path.join(rows_dir, nm)
        if not os.path.isfile(p) or os.path.islink(p):
            stop(f'{nm}: not a regular file')
        r = read_json(p)
        check_row(r, t, m, s, expect_sha, precheck, ref)
        R[(t, m, s)] = r
    return R


# ---------------------------------------------------------------------------------------------------------- readings
def primary(t, met):
    """exact for SHD (Fraction of 2,264), float for MIT-BIH macro-F1"""
    return Fr(met['correct'], NTEST[t]) if t == 'shd' else met['f1']


def rule(ds, exact):
    """5-seed rule on per-seed deltas in %p; returns (mean, n_pos, n_neg, label in {neg, pos, none, withheld})"""
    mean = sum(ds) / len(ds)
    npos, nneg = sum(1 for d in ds if d > 0), sum(1 for d in ds if d < 0)
    if not exact and abs(abs(float(mean)) - THR) <= TOL_B:
        return mean, npos, nneg, 'withheld'
    if mean <= -THR and nneg >= NEED:
        return mean, npos, nneg, 'neg'
    if mean >= THR and npos >= NEED:
        return mean, npos, nneg, 'pos'
    return mean, npos, nneg, 'none'


J1L = {'neg': 'drop shown', 'pos': 'rise shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'}
J2L = {'neg': 'causal lower shown', 'pos': 'causal higher shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'}
J3L = {'neg': 'random drop shown', 'pos': 'random rise shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'}


def cell_label(j1, j2):
    """Codex BW P1-1: observation labels; 'not shown' is neither equivalence nor a connection-count cause"""
    if j1 == 'withheld' or (j1 == 'neg' and j2 == 'withheld'):
        return 'withheld (boundary)'
    if j1 == 'pos':
        return 'causal mask raised the metric'
    if j1 == 'none':
        return 'causal metric effect not shown'
    return {'neg': 'greater drop under causal than matched random masking', 'none': 'causal drop shown, selectivity not shown',
            'pos': 'causal less harmful than matched random masking'}[j2]


def summ(ds, ex):
    a = rule(ds, ex)
    return dict(d=[float(x) for x in ds], mean=float(a[0]), n_pos=a[1], n_neg=a[2], code=a[3], exact=[str(x) for x in ds] if ex else None)


def readings(R):
    out = dict(J1={}, J2={}, cell={}, J4={}, report=dict(J3={}, per_draw={}, lodo={}, F_minus_D_J1={}))
    for t in TASKS:
        ex = t == 'shd'
        for m in MODELS:
            d1, d2, d3 = [], [], []
            dr = {f'causal-rand{i}': [] for i in range(3)} | {f'rand{i}-full': [] for i in range(3)}
            lo = {f'without rand{i}': [] for i in range(3)}
            for s in SEEDS:
                met = R[(t, m, s)]['metrics']
                f, c = primary(t, met['full']), primary(t, met['causal'])
                rr = [primary(t, met[f'rand{i}']) for i in range(3)]
                d1.append(100 * (c - f))
                d2.append(100 * (c - sum(rr) / 3))
                d3.append(100 * (sum(rr) / 3 - f))
                for i in range(3):
                    dr[f'causal-rand{i}'].append(100 * (c - rr[i])); dr[f'rand{i}-full'].append(100 * (rr[i] - f))
                    lo[f'without rand{i}'].append(100 * (c - sum(rr[j] for j in range(3) if j != i) / 2))
            a, b, e = summ(d1, ex), summ(d2, ex), summ(d3, ex)
            cell = f'{t}:{m}'
            out['J1'][cell] = dict(a, label=J1L[a['code']])
            out['J2'][cell] = dict(b, label=J2L[b['code']])
            out['cell'][cell] = cell_label(a['code'], b['code'])
            out['report']['J3'][cell] = dict(e, label=J3L[e['code']])
            out['report']['per_draw'][cell] = {kk: dict(summ(v, ex), label=J2L[rule(v, ex)[3]] if kk.startswith('causal') else J3L[rule(v, ex)[3]])
                                               for kk, v in dr.items()}
            out['report']['lodo'][cell] = {kk: dict(summ(v, ex), label=J2L[rule(v, ex)[3]]) for kk, v in lo.items()}
        v = []
        for s in SEEDS:
            p = R[(t, 'F', s)]['perm']
            v.append(sum(p[f'perm{d}']['rq']['mean'] for d in POS[t]) / len(POS[t]))
        if any(abs(x - RQ_THR) <= 1e-12 for x in v):
            lab = 'withheld (boundary)'
        else:
            lab = 'shown' if all(x >= RQ_THR for x in v) else 'not shown'
        out['J4'][t] = dict(v=v, n_ge=sum(1 for x in v if x >= RQ_THR), label=lab)
        out['report']['F_minus_D_J1'][t] = [out['J1'][f'{t}:F']['d'][i] - out['J1'][f'{t}:D']['d'][i] for i in range(5)]
    return out


# ---------------------------------------------------------------------------------------------------------- predictions
def status(ok, withheld=False):
    return 'withheld' if withheld else ('right' if ok else 'wrong')


def overall(sts):
    return 'wrong' if 'wrong' in sts else ('withheld' if 'withheld' in sts else 'right')


def score_predictions(R, rd):
    """Codex BW P2-13: the registered units (cell / task / checkpoint) are scored; boundary-withheld verdicts are 'withheld', not
    wrong; P4 is a prerequisite of any reading (fail-closed), not a scored prediction; P6 uses integer comparisons"""
    cells = [f'{t}:{m}' for t in TASKS for m in MODELS]
    sc = []
    u = {c: status(rd['J1'][c]['label'] == 'drop shown', rd['J1'][c]['code'] == 'withheld') for c in cells}
    sc.append(dict(id='P1', text='J1 drop shown in each of the four cells', units=u, overall=overall(u.values())))
    u = {c: status(rd['J2'][c]['label'] == 'not shown', rd['J2'][c]['code'] == 'withheld') for c in cells}
    sc.append(dict(id='P2', text='J2 not shown in each cell (low confidence)', units=u, overall=overall(u.values())))
    u = {t: status(rd['J4'][t]['label'] == 'shown', rd['J4'][t]['label'].startswith('withheld')) for t in TASKS}
    sc.append(dict(id='P3', text='J4 shown on each task', units=u, overall=overall(u.values())))
    sc.append(dict(id='P4', text='D invariance gates pass 10 / 10', units={}, overall='prerequisite passed (not scored)'))
    u = {}
    for t in TASKS:
        ref = (NTOK[t] - 1) / (2 * NTOK[t])                                  # recomputed, not read from the row
        for s in SEEDS:
            dv = abs(R[(t, 'D', s)]['future_score_share'] - ref)
            u[f'{t}:D:{s}'] = status(dv <= 0.10, abs(dv - 0.10) <= 1e-12)
    sc.append(dict(id='P5', text='D future score share within +-10 %p of (N - 1) / 2N (10 / 10)', units=u, overall=overall(u.values())))
    u = {}
    for t, mult in (('mb', 100), ('shd', 10)):                               # mean over 5 seeds of k / n > 1 / mult  <=>  mult * sum k > 5 n
        for m in MODELS:
            tot = sum(R[(t, m, s)]['pred_flip']['causal'] for s in SEEDS)
            u[f'{t}:{m}'] = status(mult * tot > 5 * NTEST[t])
    sc.append(dict(id='P6', text='causal prediction flips > 1 % (MIT-BIH) / > 10 % (SHD), 5-seed mean per cell', units=u, overall=overall(u.values())))
    u = {}
    for t in TASKS:
        for s in SEEDS:
            fz = R[(t, 'D', s)]['firing']
            u[f'{t}:D:{s}'] = status(fz['causal']['attn'] < fz['full']['attn'] and all(fz[f'rand{i}']['attn'] < fz['full']['attn'] for i in range(3)))
    sc.append(dict(id='P7', text='D attention-LIF firing lower than full under causal and each random mask (10 / 10)', units=u, overall=overall(u.values())))
    return sc


# ---------------------------------------------------------------------------------------------------------- output
def f4(x):
    return 'undefined' if x is None else f'{x:.4f}'


def m5(rs, f):
    v = [f(r) for r in rs]
    return None if any(x is None for x in v) else sum(v) / len(v)


def write(R, rd, sc, out, expect_sha):
    os.makedirs(out, exist_ok=True)
    L = ['# qa34 (C-i) — registered reading (summarize_qa34.py)', '',
         f'Evaluation commit {expect_sha} (= {REG_TAG}). Test-time interventions on 20 fixed checkpoints; not retraining, not a '
         'task-contribution proof. J2 compares with the three prespecified matched random masks only.', '',
         '## J1 / J2 (d = 100 (metric_A - metric_B) %p; MIT-BIH macro-F1, SHD accuracy k / 2,264)', '',
         '| cell | J1 causal - full: d per seed (42 / 7 / 2026 / 123 / 1024) | mean | + / - | J1 | J2 causal - matched random: d per seed | mean | + / - | J2 | cell label |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for c, a in rd['J1'].items():
        b = rd['J2'][c]
        L.append(f'| {c} | {" / ".join(f"{x:+.3f}" for x in a["d"])} | {a["mean"]:+.3f} | {a["n_pos"]} / {a["n_neg"]} | {a["label"]} | '
                 f'{" / ".join(f"{x:+.3f}" for x in b["d"])} | {b["mean"]:+.3f} | {b["n_pos"]} / {b["n_neg"]} | {b["label"]} | {rd["cell"][c]} |')
    L += ['', '## J4 (F, predecessor permutation, mean R_q over the registered positions per seed; a demonstration of query order sensitivity)', '',
          '| task | v per seed | seeds >= 0.05 | J4 |', '|---|---|---|---|']
    for t, a in rd['J4'].items():
        L.append(f'| {t} | {" / ".join(f"{x:.4f}" for x in a["v"])} | {a["n_ge"]} / 5 | {a["label"]} |')
    L += ['', '## Report only', '', '### mean(random) - full, per-draw and leave-one-draw-out (same 5-seed rule, no verdict on the cell)', '',
          '| cell | random - full: mean (+ / -) label | causal - rand0 / rand1 / rand2: mean label | rand0 / rand1 / rand2 - full: mean | J2 without rand0 / rand1 / rand2: mean label |',
          '|---|---|---|---|---|']
    for c in rd['J1']:
        e, pd, lo = rd['report']['J3'][c], rd['report']['per_draw'][c], rd['report']['lodo'][c]
        L.append(f'| {c} | {e["mean"]:+.3f} ({e["n_pos"]} / {e["n_neg"]}) {e["label"]} | '
                 + ' / '.join(f'{pd[f"causal-rand{i}"]["mean"]:+.3f} {pd[f"causal-rand{i}"]["label"]}' for i in range(3)) + ' | '
                 + ' / '.join(f'{pd[f"rand{i}-full"]["mean"]:+.3f}' for i in range(3)) + ' | '
                 + ' / '.join(f'{lo[f"without rand{i}"]["mean"]:+.3f} {lo[f"without rand{i}"]["label"]}' for i in range(3)) + ' |')
    L += ['', '### 5-seed means', '',
          '| key | metric full / causal / rand mean | pred flip causal / rand mean | attn firing full / causal / rand mean | future score share (uniform-pair reference) | diagonal score share | future current share pooled / non-zero-row mean (zero-row fraction) |',
          '|---|---|---|---|---|---|---|']
    for t in TASKS:
        for m in MODELS:
            rs = [R[(t, m, s)] for s in SEEDS]
            mk = 'f1' if t == 'mb' else 'acc'
            L.append(f'| {t}:{m} | {f4(m5(rs, lambda r: r["metrics"]["full"][mk]))} / {f4(m5(rs, lambda r: r["metrics"]["causal"][mk]))} / '
                     f'{f4(m5(rs, lambda r: sum(r["metrics"][f"rand{i}"][mk] for i in range(3)) / 3))} | '
                     f'{f4(m5(rs, lambda r: r["pred_flip"]["causal"] / NTEST[t]))} / {f4(m5(rs, lambda r: sum(r["pred_flip"][f"rand{i}"] for i in range(3)) / 3 / NTEST[t]))} | '
                     f'{f4(m5(rs, lambda r: r["firing"]["full"]["attn"]))} / {f4(m5(rs, lambda r: r["firing"]["causal"]["attn"]))} / '
                     f'{f4(m5(rs, lambda r: sum(r["firing"][f"rand{i}"]["attn"] for i in range(3)) / 3))} | '
                     f'{f4(m5(rs, lambda r: r["future_score_share"]))} ({(NTOK[t] - 1) / (2 * NTOK[t]):.4f}) | {f4(m5(rs, lambda r: r["diag_score_share"]))} | '
                     f'{f4(m5(rs, lambda r: r["future_current_share"]["pooled"]))} / {f4(m5(rs, lambda r: r["future_current_share"]["nonzero_row_mean"]))} '
                     f'({f4(m5(rs, lambda r: r["future_current_share"]["zero_row_fraction"]))}) |')
    L += ['', '### Suffix replacement (prefix t < c; 5-seed means): attention-current relative change / attention spike flips / prediction flips / changed-sample fraction / changed-token fraction', '',
          '| key | ' + ' | '.join(f'c{i}' for i in range(3)) + ' |', '|---|---|---|---|']
    for t in TASKS:
        for m in MODELS:
            for mo in ('full', 'causal'):
                rs = [R[(t, m, s)] for s in SEEDS]
                cells = []
                for c in CUTS[t]:
                    k = f'{c}_{mo}'
                    cells.append(f'c={c}: {f4(m5(rs, lambda r: r["suffix"][k]["z_rel"]))} / {f4(m5(rs, lambda r: r["suffix"][k]["attn_flip"]))} / '
                                 f'{f4(m5(rs, lambda r: r["suffix"][k]["pred_flip"]))} / {f4(m5(rs, lambda r: r["suffix"][k]["changed_sample_frac"]))} / '
                                 f'{f4(m5(rs, lambda r: r["suffix"][k]["changed_token_frac"]))}')
                L.append(f'| {t}:{m} {mo} | ' + ' | '.join(cells) + ' |')
    L += ['', '### Predecessor reorder at position d (5-seed means): R_q mean / median / p10 / p90 / frac >= 0.05 ; R_q between-sample reference mean ; '
          'query norm min ; attention-current change mean ; prediction flips ; last non-zero predecessor distance before -> after ; swap: identical pair fraction', '',
          '| key | ' + ' | '.join(['d1', 'd2', 'd3', 'd4']) + ' |', '|---|---|---|---|---|']
    for t in TASKS:
        for m in MODELS:
            for kd in ('perm', 'swap'):
                rs = [R[(t, m, s)] for s in SEEDS]
                cells = []
                for d in POS[t]:
                    k = f'{kd}{d}'
                    q = lambda x, y: f4(m5(rs, lambda r: r['perm'][k][x][y]))
                    cells.append(f'd={d}: {q("rq", "mean")} / {q("rq", "median")} / {q("rq", "p10")} / {q("rq", "p90")} / {q("rq", "frac_ge_005")} ; '
                                 f'{q("rq_other", "mean")} ; {q("q_norm", "min")} ; {q("z_rel", "mean")} ; {f4(m5(rs, lambda r: r["perm"][k]["pred_flip"]))} ; '
                                 f'{q("last_nonzero_pred_dist", "before_mean")} -> {q("last_nonzero_pred_dist", "after_mean")}'
                                 + (f' ; {f4(m5(rs, lambda r: r["perm"][k]["swap_identical_frac"]))}' if kd == 'swap' else ''))
                L.append(f'| {t}:{m} {kd} | ' + ' | '.join(cells) + ' |')
    L += ['', '### F - D of the J1 deltas per seed (report only; F and D are separate trainings, the seed pairing is a convention)', '']
    for t in TASKS:
        L.append(f'- {t}: {" / ".join(f"{x:+.3f}" for x in rd["report"]["F_minus_D_J1"][t])} %p')
    L += ['', '## Predictions (written 2026-12-24 10:58:24 KST; scored per registered unit)', '', '| # | prediction | units | overall |', '|---|---|---|---|']
    for p in sc:
        L.append(f'| {p["id"]} | {p["text"]} | {json.dumps(p["units"])} | {p["overall"]} |')
    with open(os.path.join(out, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    dec = dict(eval_sha=expect_sha, tag=REG_TAG, readings=rd, predictions=sc)
    with open(os.path.join(out, 'decision.json'), 'w') as f:
        json.dump(dec, f, indent=1, sort_keys=True, default=str)


def clean_code():
    """Codex BW P2-15: the registered reading needs clean tracked and untracked .py / .sh below nsmt_flif_v1 and NSMT/scripts"""
    out = git('status', '--porcelain', '--untracked-files=all', '--', '..', os.path.join('..', '..', 'scripts'))
    if out is None:
        stop('git status failed')
    bad = [ln for ln in out.splitlines() if ln.rstrip().endswith(('.py', '.sh'))]
    if bad:
        stop(f'uncommitted code: {bad[:5]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default=ROWS)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--expect-sha', default=None)
    ap.add_argument('--no-git', action='store_true', help='tests only: no tag / HEAD check; the registered paths are refused')
    ap.add_argument('--precheck', default=PRECHECK)
    ap.add_argument('--precheck-pin', default=PRECHECK_PIN)
    a = ap.parse_args()
    if a.no_git:
        if not a.expect_sha:
            stop('--no-git needs --expect-sha')
        if os.path.abspath(a.rows) == os.path.abspath(ROWS) or os.path.abspath(a.out) == os.path.abspath(OUT):
            stop('--no-git (tests) may not read the registered rows or write the registered output')
        es = a.expect_sha
    else:
        es = git('rev-parse', '--verify', f'refs/tags/{REG_TAG}^{{commit}}')
        if es is None or git('rev-parse', '--verify', 'HEAD') != es or (a.expect_sha and a.expect_sha != es):
            stop(f'HEAD is not the registration tag {REG_TAG}')
        if a.rows != ROWS or a.out != OUT or a.precheck != PRECHECK or a.precheck_pin != PRECHECK_PIN:
            stop('the registered reading uses the default paths')
        clean_code()
    if sha_file(a.precheck) != a.precheck_pin:
        stop('precheck file sha256 is not the pinned one')
    pc = read_json(a.precheck)
    ref = stored_refs()
    R = load(a.rows, es, pc, ref)
    rd = readings(R)
    sc = score_predictions(R, rd)
    write(R, rd, sc, a.out, es)
    for c in rd['cell']:
        print(f'{c}: J1 {rd["J1"][c]["label"]} ({rd["J1"][c]["mean"]:+.3f}), J2 {rd["J2"][c]["label"]} ({rd["J2"][c]["mean"]:+.3f}) -> {rd["cell"][c]}')
    for t in TASKS:
        print(f'{t}: J4 {rd["J4"][t]["label"]} ({rd["J4"][t]["n_ge"]} / 5)')
    for p in sc:
        print(f'{p["id"]}: {p["overall"]}')


if __name__ == '__main__':
    main()
