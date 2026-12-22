"""MODI 2026-12-23 (qa27 M_cal; pre-registration draft /home/yschoi/codex_audit_qa16_20261215/parallel_20261223/mcal/prereg_draft.md;
revised after Codex plan audit BE). MIT-BIH judge of the qa27 pool (scripts/qa27_driver.sh): the memoryless control with a
training-data-only Neocortex firing calibration.

Stored protocol (VAL=0; key f1 = last-epoch test macro-F1; 11 tokens; relative position bias off; seeds 42 / 7 / 2026 / 123 / 1024; the
5-seed rule: better / worse = |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign, else no clear difference; adoption bar = mean >= +0.1
%p and syops energy (syn_energy_uJ) <= 1.5x). Models:
  F     pop LIF (나), state carried across tokens (rd_pop_lif_memd), stored rows = qa16's F0 (summarize_qa16.STORED / STORED_HASH)
  M     memoryless (rd_pop_lif_memd_nml), stored rows = qa16's M0
  Mcal  memoryless + fixed per-site Neocortex input gains set before training from training batches only (rd_pop_lif_memd_nmlcal), new
Comparisons: A1 F - Mcal (primary), A2 Mcal - M (secondary), R F - M (stored, report only: +0.281 bar only at qa16). Per seed
A1 + A2 = R exactly: the two comparisons are not independent evidence and are not a decomposition of R into causes.
Readings (summarize_qa16.reading): shown / reversed / bar only / not shown, withheld on a rounding boundary.
Activation check (registered, descriptive; 5-seed means of the final test rho_neo, printed to 6 decimals):
  kept        rho(Mcal) >= rho(F) / 3
  low_at_end  rho(Mcal) <= 3 rho(M)          (low activity at the end of training; not a claim about when or why)
  partial     otherwise
  withheld when the class changes with any of rho(F), rho(Mcal), rho(M) moved by half a printed unit (8 corners). Per seed and per
  site the final firing (neuron_energy.csv) and the training trajectory (mcal_train.csv) are reported; a site whose 5-seed mean final
  firing is <= 3 rho(M) is named in a caveat (the mean over sites can hide a dead site).
Registered label (label(), first match): 1 withheld (a reading, or an activation class involving low_at_end, on a rounding boundary);
2 activation low_at_end; 3 A1 shown; 4 A1 reversed; 5 A2 shown; 6 A2 reversed; 7 otherwise. Texts in LABELS (Codex BE P1-1).
Never claimed by any outcome: "carrying the state raises accuracy"; "the stored F - M gap came from the missing firing".
Gates: (1) qa27 stage 1, one row rd_pop_lif_memd_nml seed 42 (suite flif-v1-mitbih-qa27-repro) = the stored M0 seed 42 row in every
field but time_s / sha / dir; (2) co-evidence for F's default path (Codex BE P2-6): the qa29 F gate (suite flif-v1-mitbih-qa29-repro,
rd_pop_lif_memd seed 42) at the qa29 registering commit (tag QA29_TAG; it must be an ancestor of the qa27 registering commit) = the
stored F0 seed 42 row the same way. Either missing or different: STOP (no A1 / A2).
Fail-closed: every raw.txt line a RESULT line (summarize_qa16.strict_raw), the registered condition / field set / fixed values
(check_row), the registered seeds once each, the registering sha in every suite, the exact registered run folder name, params
1083264. Artifacts of the gate and of every new run (Codex BE P1-2 / P1-3): a real run folder below its suite's log folder (no link on
the way, the file itself no link); config.pt = the qa27 manifest (base + switches; the gate with neo_mcal 0); best+model.pt = the
registered key / shape / dtype set (qa27_weight_spec.json, from the stored M0 seed 42 checkpoint; Mcal plus exactly 3 float32 0-dim
cal_gain buffers = the json gains; the gate without them), every floating tensor finite; final+result.csv = the raw row; the metrics
recomputed from confusion_matrix.csv (n_test, accuracies, per-class and macro F1, precision, sensitivity); rho_neo / rho_hippo and the
neuron energies recomputed from neuron_energy.csv, syn energy = total - neuron model energy; best_log_0.csv epochs 0..29; the file
hashes recorded by the driver right after each stage (results/flif-v1-qa27-stage{1,2}-record.txt). Mcal also: mcal_calib.json strict
(no duplicate key, no NaN / Infinity) with the registered constants and data hashes, run identity (seed, folder, commit), consistent
counts (8,650,752 elements per site, rate = spikes / elements, search = target = achieved = initial diagnostics), the bracket at
adjacent float32 gains (gain_below = nextafter(gain, -inf)), gains > 1, the zero-gradient lists recomputed; mcal_train.csv with the
registered 18 columns, epochs 0..29 in order, 150 batches each, finite values in range; mcal_run.json hashes = the files and the final
state. Code: the registering commit differs from BASE_SHA only in TRAIN_CHANGED and NONTRAIN; official output only at the
pre-registration tag with HEAD = the tag; any skipped check writes to a temporary folder outside forecasting/results only.
usage (forecasting folder): python summarize_qa27.py [--precheck | --gate-only]                       (official: tag = HEAD)
       python summarize_qa27.py --sha S [--no-artifacts] [--no-code-check] --out <tmp dir>         (unofficial)
       python summarize_qa27.py --make-manifest <config.pt of a 1-epoch scratch smoke of rd_pop_lif_memd_nmlcal seed 42>
       python summarize_qa27.py --make-weight-spec <stored M0 seed 42 best+model.pt>
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess

import summarize_qa16 as J

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = J.S5
POP = J.POP
NML = J.NML
NMLCAL = POP + '_nmlcal'
BASE_SHA = '6dd0070fc'
TAG = 'exp/nsmt-flif-neo-20261223-qa27-prereg'
OUTN = 'flif-v1-qa27'
OFFICIAL_OUT = os.path.join(HERE, 'results', OUTN)
GM, ST = 'flif-v1-mitbih-qa27-repro', 'flif-v1-mitbih-qa27t'
QA29_GM = 'flif-v1-mitbih-qa29-repro'          # qa29 stage 1: rd_pop_lif_memd seed 42 (co-evidence for F's default path)
QA29_TAG = 'exp/nsmt-flif-neo-20261223-qa29-prereg'   # qa29 was registered before qa27 (f3b081f37): its F gate runs at that commit
PARAMS = '1083264'
N_TEST = 32833
# MODI 2026-12-23 (qa27 integration, prereg_draft section 11): the registering commit = INT_SHA (exp/nsmt-flif-neo tip, which holds
# qa29's change of five training files) + the qa27 change. BASE_SHA stays 6dd0070fc (the stored rows and build b1 / b3 refer to it):
# the registered diff = BASE_SHA -> TRAIN_BLOBS for the training files (qa29 + qa27 contents together), and exactly listed non-training
# files (the qa27 ones and those other streams added between BASE_SHA and INT_SHA; no glob). Text results ('/results/') pass as before.
INT_SHA = '1d00b6665'
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'layers.py', 'model.py', 'config.py', 'load_model.py', 'train.py', 'mcal.py', 'scripts/run_mitbih4.sh')}
NONTRAIN_QA27 = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('check_qa27_build.py', 'check_qa27_reload.py')} | {
    f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
        'summarize_qa27.py', 'test_summarize_qa27.py', 'scripts/qa27_driver.sh', 'scripts/check_qa27_cmd.sh', 'qa27_config_manifest.json',
        'qa27_weight_spec.json')}
# = git diff --name-status BASE_SHA INT_SHA -- NSMT/nsmt_flif_v1 NSMT/scripts: every 'A' path outside '/results/' (34; all added, none
# changed; the five changed files are qa29's training files, in TRAIN_CHANGED). The training path loads none of them (build b4).
OTHER_NONTRAIN = {f'NSMT/nsmt_flif_v1/{f}' for f in (
    'classification/check_e18br_paths.py', 'classification/check_qa25_parity.py', 'classification/check_qa29_build.py',
    'classification/check_qa29_reload.py', 'classification/check_state_iv.py', 'classification/e18br_eval.py',
    'classification/make_qa25_manifest.py', 'classification/qa25_manifest.json', 'classification/qa26_ckpt_manifest.json',
    'classification/qint_eval_ett.py', 'classification/qint_eval_x0m.py', 'classification/scripts/check_qa24_driver.sh',
    'classification/scripts/check_qa25_cmd.sh', 'classification/scripts/check_qa28_cmd.sh', 'classification/scripts/qa24_x0m_run.sh',
    'classification/scripts/qa25_qint_ett_run.sh', 'classification/scripts/qa26_driver.sh', 'classification/scripts/qa28_xplus_driver.sh',
    'classification/scripts/run_xplus.sh', 'classification/state_iv.py', 'classification/test_e18br_judge.py',
    'classification/test_qint_eval_ett.py', 'classification/test_qint_eval_x0m.py', 'classification/test_xplus_judge.py',
    'classification/test_xplus.py', 'classification/train_xplus.py', 'classification/xplus_data.py', 'classification/xplus_eval.py',
    'forecasting/make_qa29_manifest.py', 'forecasting/qa29_config_manifest.json', 'forecasting/scripts/check_qa29_cmd.sh',
    'forecasting/scripts/qa29_driver.sh', 'forecasting/summarize_qa29.py', 'forecasting/test_summarize_qa29.py')}
NONTRAIN = NONTRAIN_QA27 | OTHER_NONTRAIN
# git blob ids of the TRAIN_CHANGED files as reviewed: `git hash-object` on the integrated tree (INT_SHA + qa27, 2026-12-23)
TRAIN_BLOBS = {
    'NSMT/nsmt_flif_v1/classification/layers.py': '2b2a86b5c14b26ea3e418fe93c9af642bdd4a154',
    'NSMT/nsmt_flif_v1/classification/model.py': '0e44ff6a0fb8699117f070150510d1deabe9833b',
    'NSMT/nsmt_flif_v1/classification/config.py': 'ae0a8f1ca48dee9a8a22fb4775cc17a185722d32',
    'NSMT/nsmt_flif_v1/classification/load_model.py': 'af2d307bcd23c8055049b5317bef21ee51e69e28',
    'NSMT/nsmt_flif_v1/classification/train.py': '55f0db3bc5318f9ebb83305d2b21a89395b688ea',
    'NSMT/nsmt_flif_v1/classification/mcal.py': '921dbe673aa22517e9c57b18681f1ed27e21d340',
    'NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh': '025a379d6885bb1d231cebcd4620b5495f493556',
}
MANIFEST = os.path.join(HERE, 'qa27_config_manifest.json')
WSPEC = os.path.join(HERE, 'qa27_weight_spec.json')
# registered calibration constants and data hashes (mcal.py; the same for every seed: training data only, fixed indices)
CAL = dict(version='qa27-mcal-2', cal_seed=20261223, cal_batches=4, cal_bs=512, log2_range=[-4.0, 12.0], iters=40, n_train=76612,
           sites=['emb', 'L0', 'L1'], labels=[1711, 47, 129, 14, 147],
           idx_sha256='762e0966fe541f92a842192585441957e63cd7cbde43db9bd3484d7f5a5daa8a',
           x_sha256='e4bb7918038fb83c72404c08733f44d41ecc3750a69b0379e32e1115ff4cb659')
SITE_ELEMS = 8650752                              # 4 x 512 samples x 11 tokens x 384 channels
GAIN_KEYS = {'emb': 'encoding_neo.emb_lif.cal_gain', 'L0': 'time_block.Mem.0.lif.cal_gain', 'L1': 'time_block.Mem.1.lif.cal_gain'}
SITE_MODULES = {'emb': 'encoding_neo.emb_lif.neuron', 'L0': 'time_block.Mem.0.lif.neuron', 'L1': 'time_block.Mem.1.lif.neuron'}
TRAIN_FIELDS = (['epoch'] + [f'{s}_{k}' for s in ('emb', 'L0', 'L1') for k in ('rate', 'dead')]
                + ['m_norm', 'q_norm', 's_rms', 's_abs', 's_rowstd', 'batches', 'L0_win_dw', 'L1_win_dw', 'L1_soma_dw', 'L1_bnb_dw',
                   'qbn_b_dw'])                    # = mcal.TrainProbe.FIELDS
TRAIN_BATCHES = 150                               # ceil(76,612 / 512)
EPOCHS = 30
RUN_FILES = ('model_state/config.pt', 'model_state/best+model.pt', 'log/final+result.csv', 'log/confusion_matrix.csv',
             'log/neuron_energy.csv', 'log/best_log_0.csv')
MCAL_FILES = ('log/mcal_calib.json', 'log/mcal_train.csv', 'log/mcal_run.json')
CSV_KEYS = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1',
            'acc2', 'acc3', 'acc4', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ',
            'rho_neo', 'rho_hippo', 'n_test')     # the runner's copy of final+result.csv into the RESULT line
NE_COLS = ['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J']
HALF6 = 5e-7 * J.OUTWARD                          # half a printed unit of a 6-decimal value
LABELS = {   # Codex BE P1-1 table (Korean = registered text; English = the same sentence)
    1: ('반올림 경계로 종합 판정 보류', 'overall reading withheld (rounding boundary)'),
    2: ('학습 종료 후 대조군 발화율이 낮아 활성 보정의 해석을 제한한다',
        "the control's firing at the end of training is low; this limits the interpretation of the activation calibration"),
    3: ('초기 발화 수를 보정한 M_cal보다 F의 macro-F1이 뚜렷하게 높았다',
        'F had a clearly higher macro-F1 than M_cal (initial spike counts calibrated)'),
    4: ('F보다 M_cal의 macro-F1이 뚜렷하게 높았다', 'M_cal had a clearly higher macro-F1 than F'),
    5: ('M_cal이 M보다 뚜렷하게 높았다. A1은 기준 미충족이다', 'M_cal was clearly higher than M; A1 did not meet the criterion'),
    6: ('M_cal이 M보다 뚜렷하게 낮았다. A1은 기준 미충족이다', 'M_cal was clearly lower than M; A1 did not meet the criterion'),
    7: ('두 비교 모두 뚜렷한 차이 기준을 충족하지 못했다', 'neither comparison met the clear-difference criterion'),
}
FORBIDDEN = ('상태를 이어 가는 것이 정확도를 올린다 (carrying the state raises accuracy)',
             '기존 F − M 차이는 발화 부족 때문에 생겼다 (the stored F - M gap came from the missing firing)')


def stop(msg):
    J.stop(msg)


def sp(cond):
    return J.sp(cond, '0')


def base_name(s):
    return f'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nomem_ncal_nresms_nalif_psi0.5_nromemd_wdx'


def folder_exact(d, x, suite, s):
    p = d.get('dir', '')
    q = p.split('/')
    return (p == os.path.normpath(p) and '/../' not in p and len(q) >= 6 and q[-1] == base_name(s)
            and re.fullmatch(J.run_dir_re(x, s), q[-2]) is not None and re.fullmatch(r'\d{6}', q[-3]) is not None
            and q[-2].startswith(q[-3] + '+') and q[-4] == 'MITBIH' and q[-5] == suite)


# ---------------------------------------------------------------- strict readers / hashes
def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f'duplicate key {k}')
        d[k] = v
    return d


def _no_const(c):
    raise ValueError(f'non-standard constant {c}')


def strict_json(p, where):
    try:
        with open(p) as f:
            return json.load(f, object_pairs_hook=_no_dup, parse_constant=_no_const)
    except (ValueError, OSError) as e:
        stop(f'{where}: {os.path.basename(p)} is not strict JSON ({e})')


def file_sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def state_sha256(sd):
    """= mcal.state_sha256 (key, dtype, shape and CPU bytes of every tensor, in key order)"""
    import torch
    h = hashlib.sha256()
    for k in sd:
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode() + b'|' + str(t.dtype).encode() + b'|' + str(tuple(t.shape)).encode() + b'|')
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()


def fin(v, where, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (lo is not None and v < lo) \
            or (hi is not None and v > hi):
        stop(f'{where}: {v!r} is not a finite number in [{lo}, {hi}]')
    return v


# ---------------------------------------------------------------- rows
def load_new(cls, sha):
    x = sp(NMLCAL)
    out = {}
    for d in J.strict_raw(os.path.join(cls, ST, 'raw.txt')):
        s = d.get('seed')
        where = f'{ST} {d.get("cond")} seed {s}'
        if not J.match(d, x):
            stop(f'{where}: not the registered condition (cond / lr / val / pe / epochs / token options)')
        if s not in S5:
            stop(f'{where}: unexpected seed')
        if s in out:
            stop(f'{where}: duplicate seed')
        J.check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want the registering commit {sha})')
        if d['params'] != PARAMS:
            stop(f'{where}: params {d["params"]} (want {PARAMS})')
        if not folder_exact(d, x, ST, s):
            stop(f'{where}: run folder is not the registered name ({base_name(s)}): {d.get("dir")}')
        out[s] = d
    if set(out) != set(S5):
        stop(f'{ST}: seeds {sorted(out)} (want {list(S5)})')
    return out


def sha_ok(row_sha, want):
    """want = a full 40-hex commit (the row's sha = an abbreviation of it, >= 7 hex) or the exact registering short sha"""
    if re.fullmatch(r'[0-9a-f]{40}', want):
        return isinstance(row_sha, str) and re.fullmatch(r'[0-9a-f]{7,40}', row_sha) is not None and want.startswith(row_sha)
    return row_sha == want


def gate_row(cls, sha, suite, x, key):
    """one row, cond x seed 42, the registering sha, the registered folder; = the stored row of `key` seed 42 but time_s / sha / dir"""
    rows = J.strict_raw(os.path.join(cls, suite, 'raw.txt'))
    if len(rows) != 1 or not J.match(rows[0], x) or rows[0].get('seed') != '42':
        stop(f'{suite}: want exactly 1 row, {x["cond"]} seed 42 (got {len(rows)})')
    g, r = rows[0], J.load_stored(cls, key)['42']
    where = f'gate {suite} {x["cond"]}'
    J.check_row(g, x, where)
    if not sha_ok(g.get('sha'), sha):
        stop(f'{where}: sha {g.get("sha")} (want the registering commit {sha})')
    if g['params'] != PARAMS:
        stop(f'{where}: params {g["params"]} (want {PARAMS})')
    if not J.folder_exact(g, x, suite, '42'):
        stop(f'{where}: run folder is not the registered name: {g.get("dir")}')
    free = {'time_s', 'sha', 'dir'}
    if list(g) != list(r):
        stop(f'{where}: fields / order differ from the stored row: {sorted(set(g) ^ set(r))}')
    diff = sorted(k for k in g if k not in free and g[k] != r[k])
    if diff:
        stop(f'{where}: differs from the stored row in {diff[:8]}')
    return g, dict(cond=x['cond'], suite=suite, sha=g['sha'], stored=J.STORED[key][0][0], stored_sha=r['sha'], fields=len(g) - len(free),
                   f1=g['f1'])


# ---------------------------------------------------------------- manifest / weight spec
_MAN = {}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        m = strict_json(MANIFEST, 'manifest')
        if set(m) != {'note', 'runspec', 'delta', 'base'} or m['delta'] != dict(neo_memoryless=True, neo_mcal=1, ssa_pe=0) \
                or set(m['runspec']) != {'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'seed'} \
                or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        for k in ('neo_key_neo', 'neo_linrec'):              # qa29 / qa30 options: absent (older code) or explicitly 0
            if k in m['base'] and not J.same(m['base'][k], 0):
                stop(f'{MANIFEST}: {k} = {m["base"][k]!r} (want 0)')
        _MAN.update(m)
    return _MAN


_WS = {}


def weight_spec():
    if not _WS:
        if not os.path.isfile(WSPEC):
            stop(f'missing {WSPEC}')
        w = strict_json(WSPEC, 'weight spec')
        if set(w) != {'note', 'source', 'source_sha256', 'M'} or not isinstance(w['M'], list) or len(w['M']) < 10:
            stop(f'{WSPEC}: not the registered layout')
        _WS.update(w)
    return _WS


def cfg_problems(cfg, d, s, mcal=1):
    m = manifest()
    want = dict(m['base'])
    want.update(m['delta'])
    want['neo_mcal'] = mcal
    bad = {}
    keys = set(want) | set(m['runspec'])
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    for k, v in want.items():
        if k not in cfg or not J.same(cfg[k], v):
            bad[k] = (cfg.get(k, '<absent>'), v)
    if not J.same(cfg.get('seed'), int(s)):
        bad['seed'] = cfg.get('seed')
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and f'/MITBIH/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
    if not (type(cfg.get('model_params')) is int and str(cfg['model_params']) == PARAMS == d['params']):
        bad['model_params'] = cfg.get('model_params')
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    return bad


def check_weights(sd, where, mcal):
    import torch
    if not isinstance(sd, dict) or not all(isinstance(v, torch.Tensor) for v in sd.values()):
        stop(f'{where}: best+model.pt is not a state_dict of tensors')
    want = {k: (dt, list(shp)) for k, dt, shp in weight_spec()['M']}
    if mcal:
        want.update({k: ('torch.float32', []) for k in GAIN_KEYS.values()})
    got = {k: (str(v.dtype), list(v.shape)) for k, v in sd.items()}
    if set(got) != set(want):
        stop(f'{where}: weight keys differ from the registered set: {sorted(set(got) ^ set(want))[:6]}')
    bad = [k for k in want if got[k] != want[k]]
    if bad:
        stop(f'{where}: weight dtype / shape differ: {[(k, got[k], want[k]) for k in bad[:4]]}')
    nf = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if nf:
        stop(f'{where}: non-finite weights in {nf[:4]}')


# ---------------------------------------------------------------- run folder artifacts (gates and new runs)
def run_files(d, where, root, mcal):
    if not J.under(d['dir'], root):
        stop(f'{where}: run folder is not a real folder below {root} (no link on the way): {d["dir"]}')
    for sub in ('log', 'model_state'):
        if not J.under(os.path.join(d['dir'], sub), root):
            stop(f'{where}: {sub} is not a real folder below {root}')
    names = RUN_FILES + (MCAL_FILES if mcal else ())
    for f in names:
        p = os.path.join(d['dir'], f)
        if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) == 0:
            stop(f'{where}: missing / empty / linked {f}')
    if not mcal:
        for f in MCAL_FILES:
            if os.path.lexists(os.path.join(d['dir'], f)):
                stop(f'{where}: {f} present in a run without the calibration')
    return {f: os.path.join(d['dir'], f) for f in names}


def check_final(d, p, where):
    """final+result.csv (header + one row, ', '-separated as test.evaluation writes it) = the raw row (the runner's copy)"""
    rows = [ln.rstrip('\n').split(', ') for ln in open(p) if ln.strip()]
    if len(rows) != 2 or len(rows[0]) != len(rows[1]) or len(set(rows[0])) != len(rows[0]):
        stop(f'{where}: final+result.csv is not one header and one row')
    c = dict(zip(*rows))
    for k in CSV_KEYS:
        if c.get(k) != d[k]:
            stop(f'{where}: final+result.csv {k} = {c.get(k)} but the raw row has {d[k]}')
    if c.get('energy') != d['syn_energy_uJ'] + ' uJ' or c.get('firing_rate') != d['firing_rate'] + ' %':
        stop(f'{where}: final+result.csv energy / firing rate differ from the raw row')
    if c.get('capacity') != f'{int(d["params"]) / 1e6:.4f} M':
        stop(f'{where}: final+result.csv capacity {c.get("capacity")} vs params {d["params"]}')
    return c


def check_confusion(d, p, where):
    """recompute the test metrics from confusion_matrix.csv (rows = true class); compare within the printed rounding + float32 slack"""
    rows = [ln.strip().split(',') for ln in open(p) if ln.strip()]
    if len(rows) != 6 or rows[0] != ['true\\pred', '0', '1', '2', '3', '4'] or [r[0] for r in rows[1:]] != ['0', '1', '2', '3', '4']:
        stop(f'{where}: confusion_matrix.csv layout')
    try:
        C = [[int(v) for v in r[1:]] for r in rows[1:]]
    except ValueError:
        stop(f'{where}: confusion_matrix.csv has a non-integer entry')
    if any(len(r) != 5 or min(r) < 0 for r in C):
        stop(f'{where}: confusion_matrix.csv entries')
    n = sum(map(sum, C))
    if n != N_TEST or str(n) != d['n_test']:
        stop(f'{where}: confusion matrix total {n} (raw n_test {d["n_test"]}, registered {N_TEST})')
    tp = [C[i][i] for i in range(5)]
    row = [sum(C[i]) for i in range(5)]
    col = [sum(C[i][j] for i in range(5)) for j in range(5)]
    rec = [tp[i] / row[i] if row[i] else 0. for i in range(5)]
    pre = [tp[i] / col[i] if col[i] else 0. for i in range(5)]
    f1 = [2 * tp[i] / (row[i] + col[i]) if row[i] + col[i] else 0. for i in range(5)]
    want = dict(overall_acc=sum(tp) / n, average_acc=sum(rec) / 5, f1=sum(f1) / 5, precision=sum(pre) / 5, sensitivity=sum(rec) / 5,
                **{f'f1_{i}': f1[i] for i in range(5)}, **{f'acc{i}': rec[i] for i in range(5)})
    tol = 5e-7 + 2e-6                             # printed 6 decimals of a float32 torchmetrics value
    bad = {k: (d[k], round(v, 7)) for k, v in want.items() if abs(float(d[k]) - v) > tol}
    if bad:
        stop(f'{where}: metrics differ from the confusion matrix: {dict(list(bad.items())[:4])}')
    return C


def check_energy(d, p, where):
    """neuron_energy.csv: the three Neocortex sites and the hippocampus layers; rho_neo / rho_hippo and the neuron energies of the row
    recomputed (energy.FiringRateRecorder.summary, same order); syn energy = total - neuron model energy. Returns per-site final rho"""
    with open(p, newline='') as f:
        rd = list(csv.reader(f))
    if not rd or rd[0] != NE_COLS:
        stop(f'{where}: neuron_energy.csv columns')
    rows = []
    for r in rd[1:]:
        if len(r) != len(NE_COLS):
            stop(f'{where}: neuron_energy.csv row length')
        x = dict(zip(NE_COLS, r))
        try:
            for k in ('T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J'):
                x[k] = float(x[k])
        except ValueError:
            stop(f'{where}: neuron_energy.csv non-numeric value')
        if not all(math.isfinite(x[k]) for k in ('T', 'neurons_per_sample', 'rho', 'E_lif_J', 'E_fft_J', 'E_direct_J')) \
                or not 0 <= x['rho'] <= 1:
            stop(f'{where}: neuron_energy.csv value out of range ({x["module"]})')
        rows.append(x)
    neo = {x['module']: x for x in rows if x['path'] == 'neo'}
    if set(neo) != set(SITE_MODULES.values()) or any(neo[m]['T'] != 1 or neo[m]['neurons_per_sample'] != 4224 for m in neo):
        stop(f'{where}: neuron_energy.csv Neocortex rows {sorted(neo)} (want the three sites, T 1, 4224 neurons)')
    if any(x['path'] not in ('neo', 'hippo') for x in rows):
        stop(f'{where}: neuron_energy.csv path other than neo / hippo')

    def mean_rho(path):
        sel = [r for r in rows if r['path'] == path]
        return sum(r['rho'] * r['neurons_per_sample'] * r['T'] for r in sel) / sum(r['neurons_per_sample'] * r['T'] for r in sel)
    lif = sum(r['E_lif_J'] for r in rows)
    fft = sum(r['E_fft_J'] for r in rows)
    direct = sum(r['E_direct_J'] for r in rows)
    want = dict(rho_neo=f'{mean_rho("neo"):.6f}', rho_hippo=f'{mean_rho("hippo"):.6f}', neuron_lif_uJ=f'{lif * 1e6:.6f}',
                neuron_model_fft_uJ=f'{fft * 1e6:.6f}', neuron_model_direct_uJ=f'{direct * 1e6:.6f}')
    bad = {k: (d[k], v) for k, v in want.items() if d[k] != v}
    if bad:
        stop(f'{where}: neuron_energy.csv does not give the row values: {bad}')
    for tot, part in (('total_fft_uJ', 'neuron_model_fft_uJ'), ('total_direct_uJ', 'neuron_model_direct_uJ')):
        if abs(float(d[tot]) - float(d[part]) - float(d['syn_energy_uJ'])) > 0.005 + 2e-6:
            stop(f'{where}: {tot} - {part} differs from syn_energy_uJ {d["syn_energy_uJ"]}')
    return {s: neo[m]['rho'] for s, m in SITE_MODULES.items()}


def check_best_log(p, where):
    rows = list(csv.DictReader(open(p)))
    if [r.get('epoch') for r in rows] != [str(e) for e in range(EPOCHS)]:
        stop(f'{where}: best_log_0.csv epochs {[r.get("epoch") for r in rows][:4]}... (want 0..{EPOCHS - 1})')


def check_train_csv(p, where):
    with open(p, newline='') as f:
        rd = list(csv.reader(f))
    if not rd or rd[0] != TRAIN_FIELDS:
        stop(f'{where}: mcal_train.csv columns {rd[0] if rd else None} (want the registered {len(TRAIN_FIELDS)})')
    rows = rd[1:]
    if [r[0] if r else None for r in rows] != [str(e) for e in range(EPOCHS)] or any(len(r) != len(TRAIN_FIELDS) for r in rows):
        stop(f'{where}: mcal_train.csv epochs / row lengths (want 0..{EPOCHS - 1} in order)')
    out = []
    for r in rows:
        x = dict(zip(TRAIN_FIELDS, r))
        try:
            v = {k: float(x[k]) for k in TRAIN_FIELDS[1:]}
        except ValueError:
            stop(f'{where}: mcal_train.csv non-numeric value (epoch {x["epoch"]})')
        if x['batches'] != str(TRAIN_BATCHES):
            stop(f'{where}: mcal_train.csv epoch {x["epoch"]}: {x["batches"]} batches (want {TRAIN_BATCHES})')
        for k, val in v.items():
            hi = 1 if k.endswith(('_rate', '_dead')) else None
            fin(val, f'{where}: mcal_train.csv epoch {x["epoch"]} {k}', 0, hi)
        out.append(v)
    return out


def check_calib(js, d, s, sd, where):
    """mcal_calib.json: constants, run identity, consistent counts, bracket at adjacent float32 gains, gradient records"""
    import numpy as np
    for k, v in CAL.items():
        if js.get(k) != v:
            stop(f'{where}: mcal_calib.json {k} = {js.get(k)} (want {v})')
    need = {'achieved', 'cal_batches', 'cal_bs', 'cal_seed', 'gains', 'gains_hex', 'idx_sha256', 'init_diag', 'init_grad', 'iters',
            'labels', 'log2_range', 'n_train', 'run', 'search', 'sites', 'target', 'uncalibrated', 'version', 'x_sha256'}
    if set(js) != need:
        stop(f'{where}: mcal_calib.json keys {sorted(set(js) ^ need)}')
    run = js['run']
    q = d['dir'].split('/')
    if not (isinstance(run, dict) and set(run) == {'seed', 'folder', 'commit', 'init_state_sha256', 'cal_state_sha256'}
            and run['seed'] == int(s) and run['folder'] == '/'.join(q[-2:]) and isinstance(run['commit'], str)
            and re.fullmatch(r'[0-9a-f]{40}', run['commit']) and run['commit'].startswith(d['sha'])
            and all(re.fullmatch(r'[0-9a-f]{64}', str(run[k])) for k in ('init_state_sha256', 'cal_state_sha256'))):
        stop(f'{where}: mcal_calib.json run identity {run} (seed {s}, folder, commit {d["sha"]})')
    sites = CAL['sites']
    for part in ('gains', 'gains_hex', 'target', 'uncalibrated', 'achieved', 'search'):
        if not isinstance(js[part], dict) or sorted(js[part]) != sorted(sites):
            stop(f'{where}: mcal_calib.json {part} sites')
    for name in ('F', 'M', 'Mcal'):
        if not isinstance(js['init_diag'].get(name), dict) or sorted(js['init_diag'][name].get('sites', {})) != sorted(sites):
            stop(f'{where}: mcal_calib.json init_diag {name}')
    for n in sites:
        w = f'{where}: site {n}'
        for part in ('target', 'uncalibrated', 'achieved'):
            c = js[part][n]
            if set(c) != {'spikes', 'elems', 'rate', 'dead'} or c['elems'] != SITE_ELEMS or not isinstance(c['spikes'], int) \
                    or not 0 <= c['spikes'] <= SITE_ELEMS or c['rate'] != c['spikes'] / c['elems']:
                stop(f'{w}: {part} counts {c} (want {SITE_ELEMS} elements, rate = spikes / elements)')
            fin(c['dead'], f'{w} {part} dead', 0, 1)
        for name, src in (('F', 'target'), ('M', 'uncalibrated'), ('Mcal', 'achieved')):
            c = js['init_diag'][name]['sites'][n]
            if c.get('spikes') != js[src][n]['spikes'] or c.get('elems') != SITE_ELEMS:
                stop(f'{w}: init_diag {name} spikes {c.get("spikes")} vs {src} {js[src][n]["spikes"]}')
        g = js['gains'][n]
        sr = js['search'][n]
        if not isinstance(sr, dict) or set(sr) != {'target_spikes', 'spikes', 'excess', 'gain_below', 'spikes_below', 'spikes_at_gain_1'}:
            stop(f'{w}: search record keys')
        fin(g, f'{w} gain', 1, None)
        gp = float(np.nextafter(np.float32(g), np.float32(-np.inf)))
        if not (float(np.float32(g)) == g and g > 1 and float.fromhex(js['gains_hex'][n]) == g
                and sr['target_spikes'] == js['target'][n]['spikes'] and sr['spikes'] == js['achieved'][n]['spikes']
                and sr['spikes'] >= sr['target_spikes'] > sr['spikes_below'] and sr['excess'] == sr['spikes'] - sr['target_spikes']
                and sr['gain_below'] == gp and sr['spikes_at_gain_1'] < sr['target_spikes'] and sr['target_spikes'] > 0):
            stop(f'{w}: gain {g} / bracket {sr} (want a float32 gain > 1, gain_below = nextafter = {gp}, below < target <= spikes)')
        t = sd[GAIN_KEYS[n]]
        if not (str(t.dtype) == 'torch.float32' and t.dim() == 0 and float(t) == g):
            stop(f'{w}: weight buffer {t.dtype} {tuple(t.shape)} {float(t)} (want a float32 0-dim tensor = {g})')
    for name in ('F', 'M', 'Mcal'):
        gr = js['init_grad'].get(name)
        if not isinstance(gr, dict) or set(gr) != {'loss', 'ce', 'neo', 'zero_neo', 'total_abs'}:
            stop(f'{where}: init_grad {name} keys')
        fin(gr['loss'], f'{where} init_grad {name} loss', 0)
        if not all(v is None or (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0) for v in gr['neo'].values()):
            stop(f'{where}: init_grad {name} has a non-finite gradient sum')
        z = sorted(k for k, v in gr['neo'].items() if not (v or 0) > 0)
        if z != gr['zero_neo']:
            stop(f'{where}: init_grad {name} zero_neo {gr["zero_neo"]} (recomputed {z})')
    return js


def check_run_json(rj, paths, sd, where):
    need = {'version', 'calib_json_sha256', 'train_csv_sha256', 'weights_file_sha256', 'final_state_sha256', 'gains'}
    if set(rj) != need or rj['version'] != CAL['version']:
        stop(f'{where}: mcal_run.json keys / version')
    for k, f in (('calib_json_sha256', 'log/mcal_calib.json'), ('train_csv_sha256', 'log/mcal_train.csv'),
                 ('weights_file_sha256', 'model_state/best+model.pt')):
        if rj[k] != file_sha256(paths[f]):
            stop(f'{where}: mcal_run.json {k} differs from the file {f} (replaced after the run?)')
    if rj['final_state_sha256'] != state_sha256(sd):
        stop(f'{where}: mcal_run.json final_state_sha256 differs from the weights')
    if rj['gains'] != {n: float(sd[GAIN_KEYS[n]]) for n in CAL['sites']}:
        stop(f'{where}: mcal_run.json gains differ from the weights')


def read_records(paths):
    """driver records (one line per file: suite= seed= cond= sha= file= sha256=), written right after each stage"""
    rec = {}
    for p in paths:
        if not os.path.isfile(p):
            stop(f'missing driver record {p}')
        for i, ln in enumerate(open(p), 1):
            if not ln.strip():
                continue
            d = {}
            for tok in ln.split():
                k, eq, v = tok.partition('=')
                if not eq or k in d:
                    stop(f'{p}:{i}: not a record line')
                d[k] = v
            if set(d) != {'suite', 'seed', 'cond', 'sha', 'file', 'sha256'}:
                stop(f'{p}:{i}: record fields {sorted(d)}')
            key = (d['suite'], d['seed'], d['file'])
            if key in rec:
                stop(f'{p}:{i}: duplicate record {key}')
            rec[key] = d
    return rec


def check_record(rec, suite, d, paths, where):
    got = {f for (su, s, f) in rec if su == suite and s == d['seed']}
    if got != set(paths):
        stop(f'{where}: driver record files {sorted(got ^ set(paths))[:4]} differ from the run files')
    for f, p in paths.items():
        r = rec[(suite, d['seed'], f)]
        if r['cond'] != d['cond'] or r['sha'] != d['sha'] or r['sha256'] != file_sha256(p):
            stop(f'{where}: {f} differs from the hash the driver recorded after the stage')


def artifacts(d, s, suite, where, root, rec, mcal):
    """every artifact check of one run (gate: mcal False). Returns dict(weights sha256, per-site final rho, json, train rows)"""
    import torch
    paths = run_files(d, where, root, mcal)
    cfg = torch.load(paths['model_state/config.pt'], map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, d, s, mcal=1 if mcal else 0)
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {dict(list(bad.items())[:6])}')
    sd = torch.load(paths['model_state/best+model.pt'], map_location='cpu')
    check_weights(sd, where, mcal)
    check_final(d, paths['log/final+result.csv'], where)
    check_confusion(d, paths['log/confusion_matrix.csv'], where)
    site_rho = check_energy(d, paths['log/neuron_energy.csv'], where)
    check_best_log(paths['log/best_log_0.csv'], where)
    out = dict(weights_sha256=file_sha256(paths['model_state/best+model.pt']), site_rho=site_rho)
    if mcal:
        js = check_calib(strict_json(paths['log/mcal_calib.json'], where), d, s, sd, where)
        out['train'] = check_train_csv(paths['log/mcal_train.csv'], where)
        check_run_json(strict_json(paths['log/mcal_run.json'], where), paths, sd, where)
        out['json'] = js
    if rec is not None:
        check_record(rec, suite, d, paths, where)
    return out


# ---------------------------------------------------------------- code range / tag
def git(*a):
    r = subprocess.run(['git', '-C', HERE] + list(a), capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git {" ".join(a)} failed: {r.stderr.strip()[:200]}')
    return r.stdout.strip()


def changed_files(sha):
    top = git('rev-parse', '--show-toplevel')
    r = subprocess.run(['git', '-C', top, 'diff', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    return r.stdout.split()


def outside_change(files):
    return [f for f in files if '/results/' not in f and '/qa_2026' not in f and f not in NONTRAIN and f not in TRAIN_CHANGED]


def blob_at(sha, f):
    """git blob id of path f (from the repository top) at commit sha; None if absent or git fails"""
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', f'{sha}:{f}'], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def blob_problems(blob_of):
    """TRAIN_CHANGED files whose content (git blob id from blob_of(path)) is not the reviewed one in TRAIN_BLOBS"""
    if set(TRAIN_BLOBS) != TRAIN_CHANGED:
        return [f'TRAIN_BLOBS keys != TRAIN_CHANGED: {sorted(set(TRAIN_BLOBS) ^ TRAIN_CHANGED)[:4]}']
    return [f for f in sorted(TRAIN_CHANGED) if blob_of(f) != TRAIN_BLOBS[f]]


def code_same(sha):
    """the code at sha = BASE_SHA apart from TRAIN_CHANGED (with exactly the contents TRAIN_BLOBS) and NONTRAIN"""
    ch = outside_change(changed_files(sha))
    if ch:
        stop(f'code at {sha} differs from {BASE_SHA} outside the registered change: {ch[:6]}')
    bad = blob_problems(lambda f: blob_at(sha, f))
    if bad:
        stop(f'code at {sha}: registered training files differ from the reviewed contents (TRAIN_BLOBS): {bad[:6]}')


def tag_commit():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '-q', '--verify', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        stop(f'pre-registration tag {TAG} not found (official output only at the tag)')
    return r.stdout.strip()


def tag_sha():
    return git('rev-parse', '--short', tag_commit())


def head_is_tag():
    if git('rev-parse', 'HEAD') != tag_commit():
        stop(f'HEAD is not the pre-registration tag {TAG} (official output only at the tag)')


def qa29_commit():
    """the full commit of the qa29 pre-registration tag: the commit its F gate (QA29_GM) was trained at"""
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '-q', '--verify', f'{QA29_TAG}^{{commit}}'], capture_output=True, text=True)
    c = r.stdout.strip()
    if r.returncode != 0 or not re.fullmatch(r'[0-9a-f]{40}', c):
        stop(f'qa29 pre-registration tag {QA29_TAG} not found (the commit of the qa29 F gate)')
    return c


def qa29_before(sha):
    """the qa29 registering commit is an ancestor of the qa27 registering commit `sha` (the qa27 code contains the qa29 change)"""
    q = qa29_commit()
    r = subprocess.run(['git', '-C', HERE, 'merge-base', '--is-ancestor', q, sha], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'the qa29 registering commit {q[:9]} ({QA29_TAG}) is not an ancestor of {sha} (rc {r.returncode})')


# ---------------------------------------------------------------- activation / label
def act_class(rc, rf, rm):
    return 'kept' if rc >= rf / 3 else 'low_at_end' if rc <= 3 * rm else 'partial'


def activation(F, Mc, M):
    rf, rc, rm = (st.mean(float(R[s]['rho_neo']) for s in S5) for R in (F, Mc, M))
    v = act_class(rc, rf, rm)
    corners = {act_class(rc + a * HALF6, rf + b * HALF6, rm + c * HALF6) for a, b, c in itertools.product((1, -1), repeat=3)}
    return dict(rho_F=rf, rho_Mcal=rc, rho_M=rm, kept_bound=rf / 3, low_bound=3 * rm, ratio_to_F=rc / rf, ratio_to_M=rc / rm,
                verdict=v, corners=sorted(corners), rounding='stable' if corners == {v} else 'withheld (rounding boundary)')


def label(a1, a2, act, low_sites=()):
    """registered label (prereg_draft.md section 5; Codex BE P1-1): dict(code, ko, en, caveats)"""
    r1, r2 = J.reading(a1), J.reading(a2)
    cav = []
    if r1.startswith('withheld') or r2.startswith('withheld') or (act['rounding'] != 'stable' and 'low_at_end' in act['corners']):
        code = 1
    elif act['verdict'] == 'low_at_end':
        code = 2
    else:
        code = 3 if r1 == 'shown' else 4 if r1 == 'reversed' else 5 if r2 == 'shown' else 6 if r2 == 'reversed' else 7
        if act['rounding'] != 'stable':
            cav.append('활성 분류 보류: 반올림 경계 (activation class withheld: rounding boundary)')
        elif act['verdict'] == 'partial':
            cav.append('종료 시점 활성 일부 유지: 그 단서와 함께 읽는다 (activation partly kept at the end of training)')
        if low_sites:
            cav.append('종료 시점 저활성 사이트 (sites with low final firing): ' + ', '.join(low_sites))
    return dict(code=code, ko=LABELS[code][0], en=LABELS[code][1], caveats=cav)


# ---------------------------------------------------------------- build
def build(cls, sha, check_code=True, check_art=True, records=None, qa29=None):
    """qa29: the full commit of the qa29 F gate (None = the qa29 tag's commit, read from git)"""
    del J.FLAGS[:]
    q29 = qa29 if qa29 is not None else qa29_commit()
    if check_code:
        code_same(sha)
    groot = os.path.join(cls, '..', 'log')
    rec = None
    if check_art:
        rec = read_records(records if records is not None else
                           [os.path.join(HERE, 'results', f'flif-v1-qa27-stage{i}-record.txt') for i in (1, 2)])
    g, gi = gate_row(cls, sha, GM, sp(NML), 'M0')
    fg, fgi = gate_row(cls, q29, QA29_GM, sp(POP), 'F0')
    fgi['qa29_commit'] = q29
    F, M = J.load_stored(cls, 'F0'), J.load_stored(cls, 'M0')
    Mc = load_new(cls, sha)
    art = {}
    if check_art:
        art['gate'] = artifacts(g, '42', GM, f'gate {GM}', os.path.join(groot, GM), rec, mcal=False)
        for s in S5:
            art[s] = artifacts(Mc[s], s, ST, f'{ST} seed {s}', os.path.join(groot, ST), rec, mcal=True)
    a1 = J.cmp(F, Mc, S5, 'f1', 'A1 F-Mcal')
    a2 = J.cmp(Mc, M, S5, 'f1', 'A2 Mcal-M')
    ref = J.cmp(F, M, S5, 'f1', 'R F-M')
    if any(abs(x + y - z) > 1e-9 for x, y, z in zip(a1['d'], a2['d'], ref['d'])):
        stop('A1 + A2 != R per seed (internal)')
    act = activation(F, Mc, M)
    low = []
    if check_art:
        for n in CAL['sites']:
            if st.mean(art[s]['site_rho'][n] for s in S5) <= act['low_bound']:
                low.append(n)
    o = dict(sha=sha, gate=gi, gate_F_qa29=fgi, A1=a1, A2=a2, R_F_M=ref,
             readings=dict(A1=J.reading(a1), A2=J.reading(a2), R_F_M=J.reading(ref)), activation=act, low_sites=low,
             label=label(a1, a2, act, low), forbidden_claims=list(FORBIDDEN),
             note='per seed A1 + A2 = R: not independent evidence, not a decomposition of R',
             cells={k: {s: dict(f1=R[s]['f1'], syn_energy_uJ=R[s]['syn_energy_uJ'], rho_neo=R[s]['rho_neo'], dir=R[s]['dir'])
                        for s in S5} for k, R in (('F', F), ('M', M), ('Mcal', Mc))},
             extra_mults_per_sample=3 * 11 * 384, rounding_flags=list(J.FLAGS))
    if check_art:
        o['calibration'] = {s: dict(gains=art[s]['json']['gains'], excess={n: art[s]['json']['search'][n]['excess'] for n in CAL['sites']},
                                    target={n: art[s]['json']['target'][n]['rate'] for n in CAL['sites']},
                                    init_zero_grad={k: len(v['zero_neo']) for k, v in art[s]['json']['init_grad'].items()},
                                    final_site_rho=art[s]['site_rho'],
                                    train_rate={n: [r[f'{n}_rate'] for r in art[s]['train']] for n in CAL['sites']},
                                    train_dw_last={k: art[s]['train'][-1][k] for k in TRAIN_FIELDS if k.endswith('_dw')})
                            for s in S5}
        o['weights_sha256'] = {s: art[s]['weights_sha256'] for s in ['gate'] + list(S5)}
    return o


def markdown(o, unofficial=None):
    L = [f"# {OUTN}: memoryless control with a training-only Neocortex firing calibration (sha {o['sha']})", '']
    if unofficial:
        L += [f'**UNOFFICIAL: {unofficial}. Not a registered result.**', '']
    L += [f"Gates: {o['gate']['cond']} seed 42 = stored row ({o['gate']['stored']}, {o['gate']['fields']} fields), f1 {o['gate']['f1']}; "
          f"qa29 {o['gate_F_qa29']['cond']} seed 42 at {o['gate_F_qa29']['sha']} ({QA29_TAG}) = stored row ({o['gate_F_qa29']['stored']}), "
          f"f1 {o['gate_F_qa29']['f1']}.", '',
          '| comparison | mean %p | seeds + / - | verdict | energy x | bar | rounding | reading |', '|---|---|---|---|---|---|---|---|']
    for k, name in (('A1', 'F - Mcal (primary)'), ('A2', 'Mcal - M (secondary)'), ('R_F_M', 'F - M (stored, report)')):
        c = o[k]
        L.append(f"| {name} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['verdict']} | {c['energy_x']:.4f} | {c['bar']} | "
                 f"{c['rounding']} | {o['readings'][k]} |")
    a = o['activation']
    L += ['', f"Per seed A1 + A2 = R ({o['note']}).", '',
          f"Activation check: rho_neo F {a['rho_F']:.6f}, Mcal {a['rho_Mcal']:.6f}, M {a['rho_M']:.6f}; kept >= {a['kept_bound']:.6f}, "
          f"low_at_end <= {a['low_bound']:.6f} -> {a['verdict']} ({a['rounding']}; Mcal / F {a['ratio_to_F']:.3f}, Mcal / M "
          f"{a['ratio_to_M']:.2f}).", '',
          f"Label {o['label']['code']}: {o['label']['ko']} ({o['label']['en']})" + ''.join(f'; {c}' for c in o['label']['caveats']), '',
          'Not claimed by any outcome: ' + ' / '.join(o['forbidden_claims']) + '.', '',
          f"Gain multiplications not in syops: {o['extra_mults_per_sample']} per sample (3 sites x 11 tokens x 384 channels).", '']
    if o.get('calibration'):
        L += ['| seed | gain emb / L0 / L1 | excess spikes | init target % | final rho % (emb / L0 / L1) | train rate % epoch 0 -> 29 '
              '(emb / L0 / L1) | zero-grad at init (F / M / Mcal) |', '|---|---|---|---|---|---|---|']
        for s, c in o['calibration'].items():
            sites = ('emb', 'L0', 'L1')
            L.append(f"| {s} | " + ' / '.join(f"{c['gains'][n]:.4f}" for n in sites) + ' | '
                     + ' / '.join(str(c['excess'][n]) for n in sites) + ' | '
                     + ' / '.join(f"{c['target'][n] * 100:.3f}" for n in sites) + ' | '
                     + ' / '.join(f"{c['final_site_rho'][n] * 100:.3f}" for n in sites) + ' | '
                     + ' / '.join(f"{c['train_rate'][n][0] * 100:.2f} -> {c['train_rate'][n][-1] * 100:.2f}" for n in sites) + ' | '
                     + ' / '.join(str(c['init_zero_grad'][k]) for k in ('F', 'M', 'Mcal')) + ' |')
    if o['rounding_flags']:
        L += ['', 'Rounding flags: ' + '; '.join(o['rounding_flags'])]
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- generators (registration)
def make_manifest(cfg_path, out):
    """qa27_config_manifest.json from config.pt of a 1-epoch SCRATCH smoke of rd_pop_lif_memd_nmlcal seed 42 at the registering code
    (Codex BE P1-6: never from a 30-epoch or registered run): base = every key but the switches (delta) and the run-specific keys
    (runspec), epoch set to 30; a torch.device is stored as {'__device__': str}"""
    import torch
    c = torch.load(cfg_path, map_location='cpu')
    delta = dict(neo_memoryless=True, neo_mcal=1, ssa_pe=0)
    runspec = ['save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'seed']
    for k, v in delta.items():
        if not J.same(c.get(k), v):
            stop(f'{cfg_path}: {k} = {c.get(k)!r} (want {v!r}): not an _nmlcal run')
    rp = str(c.get('save_result_path', ''))
    if not (J.same(c.get('epoch'), 1) and J.same(c.get('seed'), 42) and f'+{NMLCAL}_lr0.01_v0_wdx_e1+seed42+' in rp
            and f'/{ST}/' not in rp and f'/{GM}/' not in rp):
        stop(f'{cfg_path}: not a 1-epoch smoke of {NMLCAL} seed 42 outside the registered suites (epoch {c.get("epoch")}, '
             f'folder ...{rp[-160:]})')
    base = {}
    for k, v in c.items():
        if k in delta or k in runspec:
            continue
        if type(v).__name__ == 'device':
            v = {'__device__': str(v)}
        elif not (v is None or type(v) in (int, float, str, bool) or (type(v) is list and all(type(x) in (int, float, str, bool) for x in v))):
            stop(f'{cfg_path}: {k} has a type the manifest cannot hold: {type(v).__name__}')
        base[k] = v
    base['epoch'] = EPOCHS
    for k in ('neo_key_neo', 'neo_linrec'):
        if k in base and not J.same(base[k], 0):
            stop(f'{cfg_path}: {k} = {base[k]!r} (want 0)')
    note = ('MODI 2026-12-23 qa27: full config.pt of a new run = base + the registered switches (delta) + run-specific keys (runspec, '
            'checked against the row / folder). base = config.pt of the 1-epoch scratch smoke rd_pop_lif_memd_nmlcal seed 42 at the '
            f'registering code ({os.path.basename(os.path.dirname(os.path.dirname(cfg_path)))}), epoch set to 30.')
    json.dump(dict(note=note, delta=delta, runspec=runspec, base=base), open(out, 'w'), indent=1, sort_keys=True, allow_nan=False)
    return base


def make_weight_spec(ckpt, out):
    """qa27_weight_spec.json: key / dtype / shape of the stored M0 seed 42 checkpoint (flif-v1-mitbih-ctl, read only)"""
    import torch
    sd = torch.load(ckpt, map_location='cpu')
    if not isinstance(sd, dict) or any(k.endswith('.cal_gain') for k in sd):
        stop(f'{ckpt}: not a state_dict of the memoryless model without gains')
    spec = [[k, str(v.dtype), list(v.shape)] for k, v in sd.items()]
    json.dump(dict(note='MODI 2026-12-23 qa27: weight keys / dtypes / shapes of M (rd_pop_lif_memd_nml); M_cal = these + the three '
                        'float32 0-dim cal_gain buffers. Source: the stored M0 seed 42 best+model.pt (flif-v1-mitbih-ctl, c75bce3a9).',
                   source=os.path.realpath(ckpt), source_sha256=file_sha256(ckpt), M=spec),
              open(out, 'w'), indent=1, allow_nan=False)
    return spec


def official_out_ok(out):
    """a skipped check may write only to a folder outside forecasting/results (Codex BE P1-4)"""
    r = os.path.realpath(out)
    res = os.path.realpath(os.path.join(HERE, 'results'))
    return not (r == res or r.startswith(res + os.sep))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--make-manifest', default=None, metavar='CONFIG_PT')
    ap.add_argument('--make-weight-spec', default=None, metavar='STORED_M0_CKPT')
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--sha', default=None)
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--no-artifacts', action='store_true')
    ap.add_argument('--no-code-check', action='store_true')
    a = ap.parse_args(argv)
    if a.make_manifest:
        b = make_manifest(a.make_manifest, MANIFEST)
        print(f'wrote {MANIFEST}: {len(b)} base keys')
        return
    if a.make_weight_spec:
        s = make_weight_spec(a.make_weight_spec, WSPEC)
        print(f'wrote {WSPEC}: {len(s)} tensors')
        return
    skipped = [n for n, v in (('--sha', a.sha), ('--no-artifacts', a.no_artifacts), ('--no-code-check', a.no_code_check)) if v]
    if not (a.precheck or a.gate_only):          # where the output may go: decided before anything is read
        if skipped:
            if not a.out or not official_out_ok(a.out):
                stop(f'skipped checks ({", ".join(skipped)}): --out must be a temporary folder outside forecasting/results')
            out = a.out
        else:
            if a.out and os.path.realpath(a.out) != os.path.realpath(OFFICIAL_OUT):
                stop(f'official output goes to {OFFICIAL_OUT} only')
            out = OFFICIAL_OUT
    if skipped:
        sha = a.sha or tag_sha()
    else:
        head_is_tag()
        sha = tag_sha()
    if a.precheck or a.gate_only:
        J.load_stored(a.cls, 'F0')
        J.load_stored(a.cls, 'M0')
        manifest()
        weight_spec()
        if not a.no_code_check:
            code_same(sha)
            qa29_before(sha)
        valid = '' if not skipped else f' -- NOT valid for registration ({", ".join(skipped)})'
        if a.precheck:
            print(f'PRECHECK PASS: stored F0 / M0 load (5 seeds, registered sha and content), manifest {len(manifest()["base"])} base keys, '
                  f'weight spec {len(weight_spec()["M"])} tensors, '
                  + ('code comparison skipped' if a.no_code_check else f'code at {sha} = {BASE_SHA} apart from the registered change, {QA29_TAG} an ancestor')
                  + valid)
            return
        g, gi = gate_row(a.cls, sha, GM, sp(NML), 'M0')
        if not a.no_artifacts:
            rec = read_records([os.path.join(HERE, 'results', 'flif-v1-qa27-stage1-record.txt')])
            artifacts(g, '42', GM, f'gate {GM}', os.path.join(a.cls, '..', 'log', GM), rec, mcal=False)
        print(f"GATE PASS: {gi['cond']} seed 42 = stored row ({gi['fields']} fields), f1 {gi['f1']}, sha {sha}"
              + ('' if a.no_artifacts else ', artifacts and driver record checked') + valid)
        return
    if not a.no_code_check:
        qa29_before(sha)
    o = build(a.cls, sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    o['unofficial'] = skipped
    os.makedirs(out, exist_ok=True)
    md = markdown(o, unofficial=', '.join(skipped) if skipped else None)
    open(os.path.join(out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(out, f'{OUTN}-decision.json'), 'w'), indent=1, allow_nan=False)
    print(md)


if __name__ == '__main__':
    main()
