"""MODI 2026-12-16 (user request 12-15 22:45 items 3 and 4; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-16; Codex plan audit W).
Judge of the qa17 pool (scripts/qa17_driver.sh). Self-contained: it reads RESULT rows only (strictly), plus config.pt / the weight file
of the new runs and the gates.

E18 (task-switch first gate; Codex V proposal of 12-15, rule unchanged): ETTh2 H96, input 336 = prefix 240 + recent 96, relative
position bias on, HWD=10, DROP=0.1, seeds 42 / 7 / 2026. Attention, query and head read the 24 recent tokens only; normalization uses
the recent window only; the Neocortex BatchNorms use recent-token statistics only (TailStatBN). Conditions:
  D24 Spikformer(DE), recent tokens only            D83 Spikformer(DE), all 83 tokens (59 prefix + 24 recent) in attention
  F   pop LIF (나), the Neocortex reads the 59 prefix tokens, then the 24 recent tokens (state carried across the boundary)
  FR  F with the prefix not read (boundary reset: the Neocortex starts at the first recent token; = F built for input 96)
  L   late additive fusion (qa16 L) with the prefix read      LR  L with the prefix not read
  M   memoryless Neocortex (every token alone), prefix not read     P  M + learned absolute position table (qa16 P), prefix not read
  FC  F with a content-free prefix (59 zero tokens: position, step count, charging, no content)
  FS  F with the prefix tokens shuffled (training: a new order per sample and call; evaluation: one fixed order), retrained
Rule (3-seed screen): r_s = MSE_A,s / MSE_B,s - 1 per seed (same seed), R = mean r_s (%); better = R <= -1 % and r_s < 0 in 3 / 3
seeds; worse = R >= +1 % and r_s > 0 in 3 / 3; else no clear difference. MSE / MAE margins (B - A, mean over seeds) >= 0.001 each and
energy ratio <= 1.5 = adoption bar (reported beside). Stage A pass = D83 better than D24. History-utility (HU) pass = F better than FR,
than P and than FC (each). F - M reported only. Direct superiority = F vs L; order sensitivity = F vs FS; practicality = F vs FR bar.
E18 label: A and HU pass -> add seeds 123 / 1024 to the 10 conditions (20 runs; 5-seed rule R <= -1 % and >= 4 / 5) before any claim;
otherwise (라) (re-scope the claim sentences; no dataset / length / bias search to rescue the structure). HU pass without direct
superiority -> (라) without the direct-superiority wording.

P32 (patch 32 / stride 32, no overlap; one end-pad token): ETT input 96, F (pop LIF (나)) and D (Spikformer(DE)) x ETTh2 / ETTm2 x H96 /
H720 x 3 seeds (P32 = 4 tokens, the 4th = the padded tail), against the final recipe P8 / S4 (24 tokens): stored F rows (H96
flif-v1-ett-hdrop0.1h96, H720 flif-v1-ett-hdrop0.1) and D H720 (flif-v1-ett-hd01-wo96), new D H96. 12 pairs: better = R <= -1 % and
>= 8 / 12 pairs lower; worse mirrored; bar = margins of the 4-cell means of MSE and MAE >= 0.001 and energy ratio of means <= 1.5;
efficiency criterion = R <= +0.5 %, >= 8 / 12 pairs with r <= +1 %, energy ratio <= 0.70.
MIT-BIH validation stage (VAL=1: fold 0 of the training file held out, last-epoch validation macro-F1 val_f1; the test file is scored
but not used), seeds 42 / 7 / 2026: F P32 / S32 (6 tokens) bias off / on, F 11 tokens bias on, D P32 / S32 and 11 tokens bias on; F 11
tokens bias off = stored flif-v1-mitbih-tok. Rule: |mean| >= 0.5 %p and >= 2 / 3 seeds of that sign; bar = mean >= +0.1 %p and energy
<= 1.5x; efficiency = mean >= -0.2 %p, >= 2 / 3 seeds >= -0.2 %p, energy <= 0.70x. A test-protocol (VAL=0) 5-seed confirmation is a
later, separate step.
Reproduction gates (stage 1, seed 42): F ETTh2 H96, F ETTh2 H720, D ETTh2 H720 (input 96, final recipe) and MIT-BIH F VAL=1 11 tokens
bias off; each row string-identical to its stored row in every field but time_s / sha / dir, and its config.pt = the manifest.
Fail-closed: every raw.txt line is a RESULT line of unique key=value tokens; every row matches exactly one registered cell (ds / pl /
cond / seq_len / pe / patch / stride / prefix / puse / pmode, or cond / val / pe / patch / stride for MIT-BIH, and no other option),
carries exactly the registered field set, the fixed values, metrics inside their ranges, the registered test-set size, whole-number
params / time_s, the registered seeds once each, a run folder inside its suite (new runs and gates: exactly the registered folder
names, qa17_config_manifest.json), the registered parameter count, one training sha per suite = the registering commit. config.pt of
every new run and gate = the manifest cell (every key, value and type) apart from run-specific keys checked against the row and its
folder; the weight file exists (sha256 kept). Stored rows pass the row checks and equal the content hash fixed at registration. The
code at the registering commit differs from f8edac271 only in TRAIN_CHANGED and NONTRAIN. Verdicts / bars / labels that flip when the
printed values move by half their last digit (metric and energy moved independently, 4 corners) are withheld.
usage (forecasting folder): python summarize_qa17.py [--sha S] [--precheck | --gate-only] [--no-artifacts] [--no-code-check]
       python summarize_qa17.py --make-manifest <smoke log root> --smoke-res <smoke results root>   (registration only)
       python summarize_qa17.py --print-hashes                                                     (registration only)
"""
import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CLSR = os.path.join(HERE, '..', 'classification')
S3 = ('42', '7', '2026')
POP = 'rd_pop_lif_memd'
LF, NML, NPOS, SF = POP + '_lf', POP + '_nml', POP + '_npos', 'spkall_lif'
BASE_SHA = 'f8edac271'
TAG = 'exp/nsmt-flif-neo-20261216-qa17-prereg'
GE, GM = 'flif-v1-ett-qa17-repro', 'flif-v1-mitbih-qa17-repro'
SE, SP, MV, MVB = 'flif-v1-ett-qa17e18', 'flif-v1-ett-qa17p32', 'flif-v1-mitbih-qa17v', 'flif-v1-mitbih-qa17vb'
OUTN = 'flif-v1-qa17'
OUTWARD = 1 + 1e-6          # the half unit widened outward (as summarize_qa13_judge, Codex M1 P1)
EPOCHS = {'ETTh2': 100, 'ETTm2': 50, 'MITBIH': 30}
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('model.py', 'load_model.py', 'forecast_wrap.py', 'train_forecast.py')} | {
    f'NSMT/nsmt_flif_v1/forecasting/scripts/{f}' for f in ('run_ett_dual.sh', 'run_ett_mixer.sh')}
NONTRAIN = {'NSMT/nsmt_flif_v1/classification/check_qa17_build.py'} | {f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
    'summarize_qa17.py', 'test_summarize_qa17.py', 'qa17_config_manifest.json', 'scripts/qa17_driver.sh', 'scripts/check_qa17_cmd.sh')}
MANIFEST = os.path.join(HERE, 'qa17_config_manifest.json')
FLAGS = []


class Stop(SystemExit):
    pass


def stop(msg):
    print(f'STOP: {msg}')
    raise Stop(1)


# ---------------------------------------------------------------- cells
def ec(cond, ds, pl, suite, seq='96', pe='0', patch=None, prefix=None, puse=None, pmode=None):
    return dict(task='ett', cond=cond, ds=ds, pl=pl, suite=suite, seq=seq, pe=pe, patch=patch, stride=patch, prefix=prefix, puse=puse,
                pmode=pmode)


def mc(cond, suite, pe, patch=None):
    return dict(task='mit', cond=cond, suite=suite, pe=pe, val='1', patch=patch, stride=patch)


E18C = dict(F=(POP, 'neo', 'real'), FR=(POP, 'none', 'real'), L=(LF, 'neo', 'real'), LR=(LF, 'none', 'real'), M=(NML, 'none', 'real'),
            P=(NPOS, 'none', 'real'), FC=(POP, 'neo', 'blank'), FS=(POP, 'neo', 'shuffle'), D24=(SF, 'none', 'real'), D83=(SF, 'all', 'real'))
NEW = {f'E18:{k}': ec(c, 'ETTh2', '96', SE, seq='336', pe='1', prefix='240', puse=u, pmode=m) for k, (c, u, m) in E18C.items()}
DSS, PLS = ('ETTh2', 'ETTm2'), ('96', '720')
for _ds in DSS:
    for _pl in PLS:
        NEW[f'P32:F32:{_ds}:{_pl}'] = ec(POP, _ds, _pl, SP, patch='32')
        NEW[f'P32:D32:{_ds}:{_pl}'] = ec(SF, _ds, _pl, SP, patch='32')
    NEW[f'P32:D8:{_ds}:96'] = ec(SF, _ds, '96', SP)
NEW.update({'MIT:F32:0': mc(POP, MV, '0', '32'), 'MIT:F32:1': mc(POP, MVB, '1', '32'), 'MIT:F16:1': mc(POP, MVB, '1'),
            'MIT:D32:1': mc(SF, MVB, '1', '32'), 'MIT:D16:1': mc(SF, MVB, '1')})
# stored rows the judge reuses: key -> (cell, training sha, seeds)
STORED = {}
for _ds in DSS:
    STORED[f'P32:F8:{_ds}:96'] = (ec(POP, _ds, '96', 'flif-v1-ett-hdrop0.1h96'), '8b386324b', S3)
    STORED[f'P32:F8:{_ds}:720'] = (ec(POP, _ds, '720', 'flif-v1-ett-hdrop0.1'), '1bc86ed99', S3)
    STORED[f'P32:D8:{_ds}:720'] = (ec(SF, _ds, '720', 'flif-v1-ett-hd01-wo96'), '024e4ef91', S3)
STORED['MIT:F16:0'] = (mc(POP, 'flif-v1-mitbih-tok', '0'), '6ea4f79c1', S3)
# reproduction gates: gate key -> (cell in the gate suite, stored key); seed 42
GATES = {'G:F:ETTh2:96': (ec(POP, 'ETTh2', '96', GE), 'P32:F8:ETTh2:96'), 'G:F:ETTh2:720': (ec(POP, 'ETTh2', '720', GE), 'P32:F8:ETTh2:720'),
         'G:D:ETTh2:720': (ec(SF, 'ETTh2', '720', GE), 'P32:D8:ETTh2:720'), 'G:MIT:F16:0': (mc(POP, GM, '0'), 'MIT:F16:0')}
# sha256 of the stored rows (the RESULT tokens as written, seeds in S3 order), fixed at registration (--print-hashes)
STORED_HASH = {
    'P32:F8:ETTh2:96': '65669df3b627a62eb44c6f47742d3e11dd6b049d1021ce7c2137fad9f4ea6950',
    'P32:F8:ETTh2:720': 'f4cbb191a57f0fedb8fa3f397dd1ea11b885919376cf58aad27bd281ca0217bd',
    'P32:D8:ETTh2:720': 'd23173459057b9a00a5b07dd96a164384e3c6a9d06b0132a5c736e317aae98fc',
    'P32:F8:ETTm2:96': 'a42f1dc6f6ec3987357ab8a8d8fcfbc9df7e39e542f7abba67c94a15c8b2c345',
    'P32:F8:ETTm2:720': '2f34e9079479f836036b5973c263ed4d542bac86a764e97af5a64d06f5097ef3',
    'P32:D8:ETTm2:720': 'de048efaf83df1418d8d5792e4d5caaf7b76c4bbc672307f819a9739e6bb457f',
    'MIT:F16:0': '889c98062d74b52bc110348fc8f40087dc2e71477cdd48524e80288ae8d21029',
}
# test-set size per (ds, pl): the same windows for input 96 and input 336 (the test borders start seq_len earlier); fixed at registration
NTEST = {('ETTh2', '96'): '1871520', ('ETTh2', '720'): '10891440', ('ETTm2', '96'): '7677600', ('ETTm2', '720'): '54437040'}
# 12-16 (Codex W P1-1): test MSE / MAE of the recent-mean forecast (each channel's mean of the last 96 input samples repeated over the
# horizon; standard split, train-fitted StandardScaler), computed at registration from the csv; a run within 0.1 % of both is a
# collapsed ('degenerate') run: its hippocampus output no longer reaches the head and the de-normalised output is the recent mean.
MEAN0 = {('ETTh2', '96'): (0.352984, 0.387216), ('ETTh2', '720'): (0.450991, 0.460395), ('ETTm2', '96'): (0.229412, 0.307089),
         ('ETTm2', '720'): (0.433103, 0.418852)}
DEGEN_TOL = 1e-3
ETT_ROOT = os.path.join(HERE, 'dataset', 'ETT-small')   # the dataset the runs must have read (resolved path; tests point it elsewhere)
STEPS = {('ETTh2', '96', '96'): 133, ('ETTh2', '720', '96'): 123, ('ETTm2', '96', '96'): 538, ('ETTm2', '720', '96'): 528,
         ('ETTh2', '96', '336'): 129}                   # training batches per epoch (batch 64), for the best_epoch_val_epochs check

# ---------------------------------------------------------------- rows
EBASE = ('exp ds pl cond seed mse mae val_loss_best n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ neuron_lif_uJ '
         'neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers kappa last_mse '
         'last_mae best_epoch_val_epochs params time_s seq_len drop wdx vpe hwd pe sha dir').split()
EEXTRA = ('lr', 'wd', 'bs', 'wu', 'emb', 'patch', 'stride', 'tl', 'pt', 'head', 'hrank', 'taulr', 'dhtau', 'dhlr', 'kdw', 'auxs', 'prefix',
          'puse', 'pmode')
MBASE = ('exp cond dataset seed lr val val_f1 val_tot_acc overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 '
         'acc1 acc2 acc3 acc4 neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo '
         'n_test syn_energy_uJ firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir').split()
MEXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
EPOS = ('mse', 'mae', 'val_loss_best', 'last_mse', 'last_mae', 'syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ',
        'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'total_op_M', 'params_M', 'kappa')
MUNIT = ('val_f1', 'val_tot_acc', 'overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4',
         'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'rho_hippo')
MPOS = ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syn_energy_uJ')
_RAW = {}


ROOTS = {'ett': HERE, 'mit': CLSR}                  # task folders holding results/ and log/ (tests point them elsewhere)


def raw_path(x):
    return os.path.join(ROOTS[x['task']], 'results', x['suite'], 'raw.txt')


def log_root(x):
    return os.path.join(ROOTS[x['task']], 'log', x['suite'])


def strict_raw(path):
    """every non-empty line a RESULT line of key=value tokens, non-empty parts, no repeated key"""
    if path in _RAW:
        return _RAW[path]
    if not os.path.isfile(path):
        stop(f'missing {path}')
    out = []
    for i, ln in enumerate(open(path), 1):
        t = ln.split()
        if not t:
            continue
        if t[0] != 'RESULT':
            stop(f'{path}:{i}: not a RESULT line ({ln.strip()[:100]})')
        d = {}
        for tok in t[1:]:
            k, eq, v = tok.partition('=')
            if not eq or not k or not v:
                stop(f'{path}:{i}: token is not key=value: {tok[:60]}')
            if k in d:
                stop(f'{path}:{i}: duplicate key {k}')
            d[k] = v
        out.append(d)
    _RAW[path] = out
    return out


def opt_fields(x):
    if x['task'] == 'ett':
        o = {}
        if x['patch']:
            o.update(patch=x['patch'], stride=x['stride'])
        if x['prefix']:
            o.update(prefix=x['prefix'], puse=x['puse'], pmode=x['pmode'])
        return o
    return dict(patch=x['patch'], stride=x['stride']) if x['patch'] else {}


def match(d, x, epochs=True):
    """the row belongs to cell x: identifying fields and exactly the cell's optional fields"""
    o = opt_fields(x)
    if x['task'] == 'ett':
        want = dict(ds=x['ds'], pl=x['pl'], cond=x['cond'], seq_len=x['seq'], pe=x['pe'], drop='0.1', hwd='10', wdx='1', vpe='4')
        extra = EEXTRA
    else:
        want = dict(cond=x['cond'], lr='0.01', dataset='MITBIH', wdx='1', val=x['val'], pe=x['pe'])
        if epochs:
            want.update(epochs='30', epochs_run='30')
        extra = MEXTRA
    if any(d.get(k) != v for k, v in want.items()):
        return False
    return all((d.get(k) == o[k]) if k in o else (k not in d) for k in extra)


def fnum(d, k, where):
    if k not in d:
        stop(f'{where}: no {k}')
    try:
        v = float(d[k])
    except ValueError:
        stop(f'{where}: {k}={d[k]} is not a number')
    if not math.isfinite(v):
        stop(f'{where}: {k}={d[k]} is not finite')
    return v


def whole(d, k, where):
    if not re.fullmatch(r'[1-9]\d*', d.get(k, '')):
        stop(f'{where}: {k}={d.get(k)} is not a positive whole number')


def check_row(d, x, where):
    want = (EBASE if x['task'] == 'ett' else MBASE) + list(opt_fields(x))
    if set(d) != set(want):
        stop(f'{where}: fields differ from the registered set: {sorted(set(d) ^ set(want))[:8]}')
    if x['task'] == 'ett':
        exp = 'nsmt_flif_v1_gen_ett' if x['cond'] == SF else 'nsmt_flif_v1_ett_dual'
        if d['exp'] != exp:
            stop(f'{where}: exp={d["exp"]} (want {exp})')
        for k in EPOS:
            if not fnum(d, k, where) > 0:
                stop(f'{where}: {k}={d[k]} <= 0')
        for k in ('AC_op_M', 'MAC_op_M'):
            if fnum(d, k, where) < 0:
                stop(f'{where}: {k}={d[k]} < 0')
        if not 0 < fnum(d, 'syops_firing_rate', where) <= 1:
            stop(f'{where}: syops_firing_rate={d["syops_firing_rate"]} outside (0, 1]')
        if not 0 <= fnum(d, 'rho_hippo', where) <= 1:
            stop(f'{where}: rho_hippo={d["rho_hippo"]} outside [0, 1]')
        for k in ('n', 'params', 'time_s', 'n_spiking_layers'):
            whole(d, k, where)
        if not re.fullmatch(r'\d+:\d+\.\d+:\d+:\d+/\d+', d['best_epoch_val_epochs']):
            stop(f'{where}: best_epoch_val_epochs={d["best_epoch_val_epochs"]}')
        if NTEST and d['n'] != NTEST.get((x['ds'], x['pl'])):
            stop(f'{where}: n={d["n"]} (registered test-set size {NTEST.get((x["ds"], x["pl"]))})')
    else:
        fix = dict(exp='nsmt_flif_v1_cls', alpha='0.5', lr_final='0', n_test='32833', dataset='MITBIH', wdx='1',
                   aux='0.1' if x['cond'] == SF else '0')
        for k, v in fix.items():
            if d[k] != v:
                stop(f'{where}: {k}={d[k]} (want {v})')
        for k in MUNIT:
            if not 0 <= fnum(d, k, where) <= 1:
                stop(f'{where}: {k}={d[k]} outside [0, 1]')
        for k in ('val_f1', 'f1'):
            if not fnum(d, k, where) > 0:
                stop(f'{where}: {k}={d[k]} outside (0, 1]')
        for k in MPOS:
            if fnum(d, k, where) <= 0:
                stop(f'{where}: energy {k}={d[k]} <= 0')
        if not 0 < fnum(d, 'firing_rate', where) <= 100:
            stop(f'{where}: firing_rate={d["firing_rate"]} outside (0, 100] %')
        for k in ('params', 'time_s', 'n_test'):
            whole(d, k, where)
    if x['cond'] == SF:
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: no Neocortex)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')


def tag_core(x):
    if x['task'] == 'ett':
        return f'+{x["cond"]}_hwd10'
    return f'+{x["cond"]}_lr0.01_v{x["val"]}_wdx'


def folder_ok(d, x, s):
    """stored rows: the run folder is inside its suite, carries the condition's tag and the seed"""
    p = d.get('dir', '')
    loc = f'/{x["suite"]}/{x["ds"]}/p{x["pl"]}/' if x['task'] == 'ett' else f'/{x["suite"]}/MITBIH/'
    return (p == os.path.normpath(p) and '/../' not in p and loc in p and tag_core(x) in p and f'+seed{s}+' in p
            and os.path.basename(p).startswith(f'seed{s}_'))


def under(p, root):
    """p is a real folder below root: no link on the way, the resolved path inside the resolved root"""
    rp, rr = os.path.realpath(p), os.path.realpath(root)
    return os.path.isdir(p) and rp == os.path.abspath(p) and os.path.commonpath([rp, rr]) == rr and rp != rr


def row_hash(rows, seeds):
    h = hashlib.sha256()
    for s in seeds:
        h.update((' '.join(f'{k}={v}' for k, v in rows[s].items()) + '\n').encode())
    return h.hexdigest()


def load_stored(key, check_hash=True):
    x, sha, seeds = STORED[key]
    out = {}
    for d in strict_raw(raw_path(x)):
        if not match(d, x):
            continue
        s = d.get('seed')
        where = f'{x["suite"]} {key} seed {s} (stored)'
        if s not in seeds:
            stop(f'{where}: unexpected seed (want {list(seeds)})')
        if s in out:
            stop(f'{where}: duplicate seed')
        check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want {sha})')
        if not folder_ok(d, x, s):
            stop(f'{where}: run folder outside the suite / without its tag: {d.get("dir")}')
        out[s] = d
    if set(out) != set(seeds):
        stop(f'stored {key}: seeds {sorted(out)} (want {list(seeds)})')
    if check_hash:
        if key not in STORED_HASH:
            stop(f'stored {key}: no content hash registered')
        if row_hash(out, seeds) != STORED_HASH[key]:
            stop(f'stored {key}: the rows differ from the content fixed at registration (hash {row_hash(out, seeds)[:12]})')
    return out


# ---------------------------------------------------------------- manifest (config.pt and folder names of new runs and gates)
_MAN = {}
RUNSPEC = {'ett': ('seed', 'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'root_path',
                   'best_val_loss', 'best_epoch', 'epochs_run'),
           'mit': ('seed', 'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params')}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        m = json.load(open(MANIFEST))
        want = set(NEW) | set(GATES)
        if set(m) != {'note', 'runspec', 'cells'} or set(m['cells']) != want or m['runspec'] != {k: list(v) for k, v in RUNSPEC.items()}:
            stop(f'{MANIFEST}: not the registered layout (cells {sorted(set(m.get("cells", {})) ^ want)[:4]})')
        for k, c in m['cells'].items():
            if set(c) != {'config', 'run_dir', 'base', 'params'} or set(c['config']) & set(RUNSPEC[cell(k)['task']]):
                stop(f'{MANIFEST}: cell {k} not the registered layout')
        _MAN.update(m)
    return _MAN


def cell(k):
    return NEW[k] if k in NEW else GATES[k][0]


def same(g, v):
    """value and type (Codex U P1-2: 1.0 is not 1, True is not 1); lists element by element; a device by its string"""
    if isinstance(v, dict) and set(v) == {'__device__'}:
        return type(g).__name__ == 'device' and str(g) == v['__device__']
    if isinstance(v, list):
        return type(g) in (list, tuple) and len(g) == len(v) and all(same(a, b) for a, b in zip(g, v))
    return type(g) is type(v) and g == v


def expect_cfg(x, s):
    """hand-written registered subset of config.pt (checked against the manifest at precheck and against every run)"""
    e = dict(seed=int(s), ssa_pe=int(x['pe']), model='myModel')
    if x['task'] == 'ett':
        e.update(data=x['ds'], seq_len=int(x['seq']), pred_len=int(x['pl']), epoch=EPOCHS[x['ds']], head_dropout=0.1,
                 patch_size=int(x['patch'] or 8), prefix_len=int(x['prefix'] or 0), prefix_use=x['puse'] or 'none',
                 prefix_mode=x['pmode'] or 'real')
        e.update(token_step=int(x['stride'] or 0), token_pad=int(bool(x['patch'])), head_wd=10.0, val_per_epoch=4)
        if x['prefix']:
            e.update(prefix_tokens=(59 if (x['cond'] != SF or x['puse'] == 'all') else 0), prefix_attn=int(x['puse'] == 'all'))
    else:
        e.update(epoch=30, mitbih_val=True, patch_size=32, lr=0.01, token_step=int(x['stride'] or 0), token_pad=int(bool(x['patch'])),
                 head_wd=None, val_per_epoch=1)
    if x['cond'] == SF:
        e.update(hippo_ssa=True, hippo_xattn_mode='replace')
    else:
        e.update(hippo_ssa=False, hippo_xattn_mode='query', neo_neuron='pop_lif', neo_readout='memd', neo_memoryless=(x['cond'] in (NML, NPOS)),
                 neo_late_fuse=int(x['cond'] == LF), neo_qpos=int(x['cond'] == NPOS))
    return e


def folder_exact(d, x, s, k):
    """<suite>/<ds>/p<pl>/<date>/<date>+<run_dir>/<base> (ETT) or <suite>/MITBIH/<date>/<date>+<run_dir>/<base>, names = the manifest"""
    c = manifest()['cells'][k]
    p = d.get('dir', '')
    q = p.split('/')
    loc = [x['suite'], x['ds'], f'p{x["pl"]}'] if x['task'] == 'ett' else [x['suite'], 'MITBIH']
    n = len(loc)
    return (p == os.path.normpath(p) and len(q) >= n + 4 and q[-1] == c['base'].replace('{seed}', s)
            and re.fullmatch(r'\d{6}', q[-3]) is not None and q[-2] == q[-3] + '+' + c['run_dir'].replace('{seed}', s)
            and q[-3 - n:-3] == loc)


def cfg_problems(cfg, d, x, s, k):
    c = manifest()['cells'][k]
    want = dict(c['config'])
    bad = {}
    keys = set(want) | set(RUNSPEC[x['task']])
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    for kk, v in want.items():
        if kk not in cfg or not same(cfg[kk], v):
            bad[kk] = (cfg.get(kk, '<absent>'), v)
    for kk, v in expect_cfg(x, s).items():
        if kk not in cfg or not same(cfg[kk], v):
            bad['expect:' + kk] = (cfg.get(kk, '<absent>'), v)
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and f'/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
    mp = cfg.get('model_params')
    if not (type(mp) is int and mp == c['params'] and str(mp) == d['params']):
        bad['model_params'] = (mp, c['params'], d['params'])
    for kk, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(kk) != d['dir'] + tail:
            bad[kk] = cfg.get(kk)
    if x['task'] == 'ett':
        rp = cfg.get('root_path')
        if not (type(rp) is str and rp.rstrip('/').endswith('/nsmt_flif_v1/forecasting/dataset/ETT-small')
                and os.path.realpath(rp) == os.path.realpath(ETT_ROOT)):      # 12-16 (Codex W P2-8): the resolved dataset folder
            bad['root_path'] = (rp, os.path.realpath(ETT_ROOT))
        bv = cfg.get('best_val_loss')
        if not (type(bv) is float and math.isfinite(bv) and abs(bv - float(d['val_loss_best'])) <= 5e-7 * OUTWARD + 1e-12):
            bad['best_val_loss'] = (bv, d['val_loss_best'])
        be = d['best_epoch_val_epochs'].split(':')                 # best epoch : best val loss : epochs run : steps
        if not (type(cfg.get('best_epoch')) is int and str(cfg['best_epoch']) == be[0]):
            bad['best_epoch'] = (cfg.get('best_epoch'), be[0])
        if not (type(cfg.get('epochs_run')) is int and str(cfg['epochs_run']) == be[2] and cfg['epochs_run'] <= EPOCHS[x['ds']]):
            bad['epochs_run'] = (cfg.get('epochs_run'), be[2])
        bev = best_epoch_problem(d, x)
        if bev:
            bad['best_epoch_val_epochs'] = bev
    return bad


def best_epoch_problem(d, x):
    """12-16 (Codex W P2-8): best epoch : best val loss : epochs run : step / steps per epoch -- 0 <= best < run <= registered
    epochs, the loss = val_loss_best, the steps per epoch = the registered batch count, the step one of the 4 validation points"""
    m = re.fullmatch(r'(\d+):(\d+\.\d+):(\d+):(\d+)/(\d+)', d.get('best_epoch_val_epochs', ''))
    if not m:
        return d.get('best_epoch_val_epochs')
    b, loss, run, step, per = int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5])
    want = STEPS.get((x['ds'], x['pl'], x['seq']))
    if not (0 <= b < run <= EPOCHS[x['ds']] and loss == d.get('val_loss_best') and per == want
            and step in {math.ceil(per * j / 4) for j in range(1, 5)}):
        return (d['best_epoch_val_epochs'], f'steps/epoch {want}')
    return None


def artifacts(d, x, s, k, where):
    """the run folder is a real folder below its suite's log folder; config.pt holds the manifest cell; the weight file exists;
    returns its sha256"""
    import torch
    root = log_root(x)
    if not under(d['dir'], root) or not under(os.path.join(d['dir'], 'model_state'), root):
        stop(f'{where}: run folder is not a real folder below {root}: {d["dir"]}')
    cp = os.path.join(d['dir'], 'model_state', 'config.pt')
    # ETT: checkpoint.pth = the best-validation weights (the reported test metrics), best+model.pt = the last epoch; MIT-BIH: the
    # last epoch (best+model.pt) is the judged one. 12-16 (Codex W P1-3): every weight file the reported metrics come from
    wps = [os.path.join(d['dir'], 'model_state', f) for f in (('checkpoint.pth', 'best+model.pt') if x['task'] == 'ett' else ('best+model.pt',))]
    for p in [cp] + wps:
        if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) == 0:
            stop(f'{where}: missing / empty / linked {p}')
    cfg = torch.load(cp, map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, d, x, s, k)
    if bad:
        stop(f'{where}: config.pt differs from the registered cell: {dict(list(bad.items())[:6])}')
    if x['task'] == 'ett':
        log_checks(d, where)
    out = {}
    for wp in wps:
        h = hashlib.sha256()
        with open(wp, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        out[os.path.basename(wp)] = h.hexdigest()
    return out


def log_checks(d, where):
    """12-16 (Codex W P1-3): the RESULT row = the run's own log files (best: log/final+result.csv, last: log/last/final+result.csv,
    log/best_epoch.txt)"""
    import csv
    for sub, wantw, pairs in (('', 'best', (('mse', 'mse'), ('mae', 'mae'), ('val_loss_best', 'val_loss_best'), ('syn_energy_uJ', 'syn_energy_uJ'))),
                              ('last', 'last', (('mse', 'last_mse'), ('mae', 'last_mae')))):
        p = os.path.join(d['dir'], 'log', sub, 'final+result.csv')
        if not os.path.isfile(p) or os.path.islink(p):
            stop(f'{where}: missing / linked {p}')
        rows = list(csv.DictReader(open(p)))
        if len(rows) != 1 or rows[0].get('weights') != wantw or any(rows[0].get(a) != d[b] for a, b in pairs):
            stop(f'{where}: {p} does not match the RESULT row')
    p = os.path.join(d['dir'], 'log', 'best_epoch.txt')
    if not os.path.isfile(p) or open(p).read().split() != d['best_epoch_val_epochs'].split(':'):
        stop(f'{where}: {p} does not match best_epoch_val_epochs')


def new_row_checks(d, x, s, k, sha, where):
    check_row(d, x, where)
    if d.get('sha') != sha:
        stop(f'{where}: training sha {d.get("sha")} (want the registering commit {sha})')
    if not folder_exact(d, x, s, k):
        c = manifest()['cells'][k]
        stop(f'{where}: run folder is not the registered name ({c["run_dir"]} / {c["base"]}): {d.get("dir")}')
    if d['params'] != str(manifest()['cells'][k]['params']):
        stop(f'{where}: params={d["params"]} (registered {manifest()["cells"][k]["params"]})')
    if x['task'] == 'ett' and best_epoch_problem(d, x):
        stop(f'{where}: best_epoch_val_epochs {best_epoch_problem(d, x)}')


def load_new(sha):
    """every row of the new suites is exactly one registered cell x seed"""
    out = {k: {} for k in NEW}
    seen = set()
    for su in sorted({x['suite'] for x in NEW.values()}):
        x0 = next(x for x in NEW.values() if x['suite'] == su)
        for d in strict_raw(raw_path(x0)):
            s = d.get('seed')
            m = [k for k, x in NEW.items() if x['suite'] == su and match(d, x)]
            where = f'{su} {d.get("cond")} {d.get("ds", "")} {d.get("pl", "")} seed {s}'
            if len(m) != 1:
                stop(f'{where}: unexpected row ({len(m)} registered cells match)')
            k = m[0]
            if s not in S3:
                stop(f'{where}: unexpected seed')
            if s in out[k]:
                stop(f'{where}: duplicate seed')
            new_row_checks(d, NEW[k], s, k, sha, f'{where} ({k})')
            if os.path.realpath(d['dir']) in seen:
                stop(f'{where}: run folder used twice')
            seen.add(os.path.realpath(d['dir']))
            out[k][s] = d
    for k in NEW:
        if set(out[k]) != set(S3):
            stop(f'{k}: seeds {sorted(out[k])} (want {list(S3)})')
    return out


def partial(sha, check_art=True):
    """12-16 (Codex W P2-14): during stage 2, every row written so far (a suite may be missing or incomplete) passes the row, folder,
    config.pt, log and weight-file checks of the final judge; nothing is compared or judged (read-only, run by hand)"""
    n, seen, cells = 0, set(), set()
    for su in sorted({x['suite'] for x in NEW.values()}):
        x0 = next(x for x in NEW.values() if x['suite'] == su)
        if not os.path.isfile(raw_path(x0)):
            continue
        for d in strict_raw(raw_path(x0)):
            s = d.get('seed')
            m = [k for k, x in NEW.items() if x['suite'] == su and match(d, x)]
            where = f'{su} {d.get("cond")} {d.get("ds", "")} {d.get("pl", "")} seed {s}'
            if len(m) != 1 or s not in S3 or (m[0], s) in seen:
                stop(f'{where}: unexpected, unregistered or repeated row ({len(m)} registered cells match)')
            seen.add((m[0], s))
            new_row_checks(d, NEW[m[0]], s, m[0], sha, f'{where} ({m[0]})')
            if check_art:
                artifacts(d, NEW[m[0]], s, m[0], where)
            n += 1
            cells.add(m[0])
    print(f'PARTIAL PASS: {n} rows so far ({len(cells)} of {len(NEW)} cells) pass the row / folder' +
          (' / config.pt / log / weight-file' if check_art else '') + ' checks; nothing judged')
    return n


# ---------------------------------------------------------------- code / gates
def outside_change(files):
    """12-16 (Codex W P2-14): results folders and the qa_2026* record folders of the two task folders only"""
    ok_ = re.compile(r'NSMT/nsmt_flif_v1/(forecasting|classification)/results/[^/]+/[^/]+|NSMT/nsmt_flif_v1/forecasting/qa_2026\d{4}/.+')
    return [f for f in files if not ok_.fullmatch(f) and f not in NONTRAIN and f not in TRAIN_CHANGED]


def code_same(sha):
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', '-C', top, 'diff', '-z', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    ch = outside_change([f for f in r.stdout.split('\0') if f])
    if ch:
        stop(f'code at {sha} differs from {BASE_SHA} outside the registered change: {ch[:6]}')
    return True


def tag_sha():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'pre-registration tag {TAG} not found (pass --sha)')
    return r.stdout.strip()


def gates(sha, check_art=True):
    out = []
    for su in (GE, GM):
        x0 = next(g[0] for g in GATES.values() if g[0]['suite'] == su)
        n = len(strict_raw(raw_path(x0)))
        w = sum(g[0]['suite'] == su for g in GATES.values())
        if n != w:
            stop(f'{su}: {n} rows, want {w}')
    for gk, (x, key) in GATES.items():
        rows = strict_raw(raw_path(x))
        m = [d for d in rows if match(d, x)]
        if len(m) != 1 or m[0].get('seed') != '42':
            stop(f'{x["suite"]}: {len(m)} rows for gate {gk} (want 1, seed 42)')
        g, r = m[0], load_stored(key)['42']
        where = f'gate {gk}'
        new_row_checks(g, x, '42', gk, sha, where)
        free = {'time_s', 'sha', 'dir'}
        if set(g) != set(r):
            stop(f'{where}: fields differ from the stored row: {sorted(set(g) ^ set(r))}')
        diff = sorted(k for k in g if k not in free and g[k] != r[k])
        if diff:
            stop(f'{where}: differs from the stored row in {diff[:8]} ({ {k: (g[k], r[k]) for k in diff[:4]} })')
        wsha = artifacts(g, x, '42', gk, where) if check_art else None
        out.append(dict(gate=gk, stored=STORED[key][0]['suite'], stored_sha=r['sha'], fields=len(g) - len(free),
                        metric=g.get('mse', g.get('val_f1')), weights_sha256=wsha))
    return out


# ---------------------------------------------------------------- statistics
def half(sv):
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2) or '')) * OUTWARD


def _ett(ma, mb, aa, ab, ea, eb, need, eff):
    r = [a / b - 1 for a, b in zip(ma, mb)]
    n = len(r)
    R = 100 * st.mean(r)
    lo, hi = sum(v < 0 for v in r), sum(v > 0 for v in r)
    v = 'better' if (R <= -1 and lo >= need) else 'worse' if (R >= 1 and hi >= need) else 'no clear difference'
    dm, da = st.mean(mb) - st.mean(ma), st.mean(ab) - st.mean(aa)
    ex = st.mean(ea) / st.mean(eb)
    acc = dm >= 0.001 - 1e-12 and da >= 0.001 - 1e-12
    o = dict(r=[100 * v_ for v_ in r], R=R, lower=lo, higher=hi, n=n, verdict=v, margin_mse=dm, margin_mae=da, energy_x=ex,
             bar='pass' if (acc and ex <= 1.5) else ('energy over' if acc else 'below'))
    if eff:
        ok_ = sum(v_ <= 0.01 for v_ in r)
        o['efficiency'] = 'met' if (R <= 0.5 and ok_ >= need and ex <= 0.70) else 'not met'
        o['within_1pct'] = ok_
    return o


def ecmp(A, B, where, need, eff=False):
    """A - B on MSE over the paired rows (lists of row dicts, same order), with the rounding check (4 corners)"""
    g = lambda R, k: [float(d[k]) for d in R]              # noqa: E731
    h = lambda R, k: [half(d[k]) for d in R]               # noqa: E731
    ma, mb, aa, ab, ea, eb = g(A, 'mse'), g(B, 'mse'), g(A, 'mae'), g(B, 'mae'), g(A, 'syn_energy_uJ'), g(B, 'syn_energy_uJ')
    o = _ett(ma, mb, aa, ab, ea, eb, need, eff)
    labs = ('verdict', 'bar') + (('efficiency',) if eff else ())
    bad, alts = set(), {l: {o[l]} for l in labs}
    for sm, se in itertools.product((1, -1), (1, -1)):
        alt = _ett([x + sm * y for x, y in zip(ma, h(A, 'mse'))], [x - sm * y for x, y in zip(mb, h(B, 'mse'))],
                   [x + sm * y for x, y in zip(aa, h(A, 'mae'))], [x - sm * y for x, y in zip(ab, h(B, 'mae'))],
                   [x + se * y for x, y in zip(ea, h(A, 'syn_energy_uJ'))], [x - se * y for x, y in zip(eb, h(B, 'syn_energy_uJ'))], need, eff)
        bad |= {l for l in labs if alt[l] != o[l]}
        for l in labs:
            alts[l].add(alt[l])
    o['alt'] = {l: sorted(v) for l, v in alts.items() if len(v) > 1}     # 12-16 (Codex W P1-4): both readings kept
    o['rounding'] = 'stable' if not bad else 'rounding boundary: ' + ', '.join(sorted(bad)) + ' flip within the output rounding (withheld)'
    if bad:
        FLAGS.append(f'{where}: {", ".join(sorted(bad))}')
    o['where'] = where
    return o


def _mit(d, ea, eb):
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= 2) else 'worse' if (m <= -0.5 and neg >= 2) else 'no clear difference'
    ex = st.mean(ea) / st.mean(eb)
    eff = 'met' if (m >= -0.2 and sum(x >= -0.2 for x in d) >= 2 and ex <= 0.70) else 'not met'
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar='pass' if (m >= 0.1 and ex <= 1.5) else 'below', efficiency=eff)


def mcmp(A, B, where):
    """A - B on val_f1 (%p), 3 seeds; rounding check: F1 and energy moved independently by half their last digit (4 corners)"""
    d = [100 * (float(a['val_f1']) - float(b['val_f1'])) for a, b in zip(A, B)]
    bd = [100 * (half(a['val_f1']) + half(b['val_f1'])) for a, b in zip(A, B)]
    ea, eb = [float(a['syn_energy_uJ']) for a in A], [float(b['syn_energy_uJ']) for b in B]
    ha, hb = [half(a['syn_energy_uJ']) for a in A], [half(b['syn_energy_uJ']) for b in B]
    o = _mit(d, ea, eb)
    bad, alts = set(), {l: {o[l]} for l in ('verdict', 'bar', 'efficiency')}
    for sf, se in itertools.product((1, -1), (1, -1)):
        alt = _mit([x + sf * y for x, y in zip(d, bd)], [x + se * y for x, y in zip(ea, ha)], [x - se * y for x, y in zip(eb, hb)])
        bad |= {l for l in ('verdict', 'bar', 'efficiency') if alt[l] != o[l]}
        for l in alts:
            alts[l].add(alt[l])
    o['alt'] = {l: sorted(v) for l, v in alts.items() if len(v) > 1}
    o['rounding'] = 'stable' if not bad else 'rounding boundary: ' + ', '.join(sorted(bad)) + ' flip within the output rounding (withheld)'
    if bad:
        FLAGS.append(f'{where}: {", ".join(sorted(bad))}')
    o['where'] = where
    return o


def wh(c):
    return c['rounding'] != 'stable'


def degenerate(d, x):
    """12-16 (Codex W P1-1): an ETT run whose test MSE and MAE are both within 0.1 % of the recent-mean forecast (MEAN0)"""
    m0, a0 = MEAN0[(x['ds'], x['pl'])]
    return abs(float(d['mse']) / m0 - 1) <= DEGEN_TOL and abs(float(d['mae']) / a0 - 1) <= DEGEN_TOL


RECIPE_FAIL = ('withheld: recipe failure (collapsed run(s) at the recent-mean forecast: {}) -> no decision from these comparisons; '
               'not read as a dataset / history failure, no seed excluded, no dataset switch; the recipe is examined and re-registered')


def e18_label(A, HU, FL, deg=()):
    """registered E18 label (Codex V rule): A = D83 vs D24, HU = F vs FR / P / FC (each better), direct = F vs L; a collapsed run in
    any E18 condition withholds it first (12-16, Codex W P1-1); A = whether the registered Spikformer(DE) setting gains from the longer
    input, not whether ETTh2 holds useful history (Codex W P2-6)"""
    if deg:
        return RECIPE_FAIL.format(', '.join(deg))
    if wh(A) or any(wh(c) for c in HU.values()):
        return 'withheld (rounding boundary in stage A or history utility): no decision; report both readings'
    a = A['verdict'] == 'better'
    hu = all(c['verdict'] == 'better' for c in HU.values())
    if a and hu:
        lab = ('E18 passed (stage A and history utility): run seeds 123 / 1024 for the 10 conditions (20 runs; 5-seed rule R <= -1 % and '
               '>= 4 / 5) before any claim')
        if FL['verdict'] != 'better' or wh(FL):
            lab += '; direct superiority (F vs L) not shown -> any later claim leaves out the direct-superiority wording'
        return lab
    if a:
        return ('stage A passed (the longer input helps the registered Spikformer(DE) setting) but history utility failed (the Neocortex '
                'state does not beat the '
                'boundary reset, the position-only control and the content-free prefix together) -> (라): re-scope the claim sentences; '
                'no dataset / length / bias search to rescue the structure')
    if hu:
        return ('history utility passed without stage A (recorded: the state helps although the longer input does not help the registered '
                "Spikformer(DE) setting; not read as 'ETTh2 has no useful history') -> per the rule (라): re-scope the claim sentences")
    return ("stage A and history utility both failed (not read as 'ETTh2 has no useful history') -> (라): re-scope the claim sentences; "
            'no further dataset search')


def p32_label(c1, name, deg=()):
    if deg:
        return f'{name}: ' + RECIPE_FAIL.format(', '.join(deg))
    if wh(c1):
        return f'{name}: withheld (rounding boundary)'
    if c1['verdict'] == 'better':
        return f'{name}: P32 / S32 clearly better than the current tokens' + (' and passes the adoption bar' if c1['bar'] == 'pass' else
                                                                               ' (adoption bar not passed)')
    if c1['verdict'] == 'worse':
        return f'{name}: P32 / S32 clearly worse than the current tokens'
    if c1.get('efficiency') == 'met':
        return f'{name}: P32 / S32 meets the efficiency criterion (comparable accuracy at <= 0.70x energy); no accuracy claim'
    return f'{name}: no basis to switch (no clear difference, efficiency criterion not met)'


# ---------------------------------------------------------------- build
def build(sha, check_code=True, check_art=True):
    del FLAGS[:]
    if check_code:
        code_same(sha)
    G = gates(sha, check_art)
    C = {k: load_stored(k) for k in STORED}
    Nw = load_new(sha)
    C.update(Nw)
    W = {}
    if check_art:
        for k, x in NEW.items():
            for s in S3:
                d = Nw[k][s]
                W[d['dir']] = artifacts(d, x, s, k, f'{k} seed {s}')
    rows = lambda k: [C[k][s] for s in S3]                 # noqa: E731
    o = dict(sha=sha, gates=G, rows=sum(len(v) for v in Nw.values()), weights_sha256=W)
    # E18
    e = lambda a, b, w: ecmp(rows(f'E18:{a}'), rows(f'E18:{b}'), f'E18 {w}', need=3)   # noqa: E731
    A = e('D83', 'D24', 'A D83-D24')
    HU = {'F-FR': e('F', 'FR', 'HU F-FR'), 'F-P': e('F', 'P', 'HU F-P'), 'F-FC': e('F', 'FC', 'HU F-FC')}
    FL = e('F', 'L', 'direct F-L')
    deg18 = [f'{k} seed {s}' for k in NEW if k.startswith('E18:') for s in S3 if degenerate(C[k][s], NEW[k])]
    REP = {'F-M': e('F', 'M', 'F-M'), 'F-FS': e('F', 'FS', 'order F-FS'), 'L-LR': e('L', 'LR', 'L-LR'), 'FS-FR': e('FS', 'FR', 'FS-FR'),
           'FC-FR': e('FC', 'FR', 'FC-FR'), 'P-M': e('P', 'M', 'P-M'), 'FR-D24': e('FR', 'D24', 'FR-D24'), 'F-D24': e('F', 'D24', 'F-D24'),
           'F-D83': e('F', 'D83', 'F-D83')}
    fs, ffr = REP['F-FS'], HU['F-FR']                     # 12-16 (Codex W P1-4): withholding reaches the derived readings
    order = ('withheld (recipe failure)' if deg18 else 'withheld (rounding boundary in F - FS)' if wh(fs)
             else 'order-sensitive (F better than FS)' if fs['verdict'] == 'better' else 'order sensitivity not shown (history aggregation at most)')
    prac = ('withheld (recipe failure)' if deg18 else 'F vs FR adoption bar: withheld (rounding boundary)' if wh(ffr)
            else f"F vs FR adoption bar: {ffr['bar']}")
    o['E18'] = dict(A=A, HU=HU, direct=FL, report=REP, label=e18_label(A, HU, FL, deg18), degenerate=deg18, order=order,
                    practicality=prac)
    # P32 ETT (12 pairs)
    keys = [(ds, pl) for ds in DSS for pl in PLS]
    pr = lambda m: [C[f'P32:{m}:{ds}:{pl}'][s] for ds, pl in keys for s in S3]       # noqa: E731
    P = {'C1 F32-F8': ecmp(pr('F32'), pr('F8'), 'P32 C1 F32-F8', need=8, eff=True),
         'C2 D32-D8': ecmp(pr('D32'), pr('D8'), 'P32 C2 D32-D8', need=8, eff=True),
         'C3 F32-D32': ecmp(pr('F32'), pr('D32'), 'P32 C3 F32-D32', need=8, eff=True),
         'C4 F8-D8 (report)': ecmp(pr('F8'), pr('D8'), 'P32 C4 F8-D8', need=8)}
    per = {f'{m} {ds} H{pl}': ecmp([C[f'P32:{a}:{ds}:{pl}'][s] for s in S3], [C[f'P32:{b}:{ds}:{pl}'][s] for s in S3],
                                   f'P32 cell {m} {ds} H{pl}', need=3)
           for m, a, b in (('F32-F8', 'F32', 'F8'), ('D32-D8', 'D32', 'D8')) for ds, pl in keys}
    dg = {m: [f'{m}:{ds}:{pl} seed {s}' for ds, pl in keys for s in S3 if degenerate(C[f'P32:{m}:{ds}:{pl}'][s], NEW.get(f'P32:{m}:{ds}:{pl}')
                                                                                   or STORED[f'P32:{m}:{ds}:{pl}'][0])]
          for m in ('F32', 'F8', 'D32', 'D8')}
    worst = {m: max(((k, c['R']) for k, c in per.items() if k.startswith(m)), key=lambda t: t[1]) for m in ('F32-F8', 'D32-D8')}
    o['P32'] = dict(cmp=P, per_cell=per, degenerate=dg, worst_cell=worst,
                    label_F=p32_label(P['C1 F32-F8'], 'pop LIF (나) ETT', dg['F32'] + dg['F8']),
                    label_D=p32_label(P['C2 D32-D8'], 'Spikformer(DE) ETT', dg['D32'] + dg['D8']))
    # MIT-BIH validation stage
    mr = lambda k: rows(f'MIT:{k}')                       # noqa: E731
    MB = {'E1 F32-F16 bias off': mcmp(mr('F32:0'), mr('F16:0'), 'MIT E1'), 'E2 F32-F16 bias on': mcmp(mr('F32:1'), mr('F16:1'), 'MIT E2'),
          'E3 F32-D32 bias on': mcmp(mr('F32:1'), mr('D32:1'), 'MIT E3'), 'E4 D32-D16 bias on': mcmp(mr('D32:1'), mr('D16:1'), 'MIT E4'),
          'E5 F32 off - D32 on (report)': mcmp(mr('F32:0'), mr('D32:1'), 'MIT E5'),
          'F16 on - D16 on (report)': mcmp(mr('F16:1'), mr('D16:1'), 'MIT R1'),
          'F16 bias on - off (report)': mcmp(mr('F16:1'), mr('F16:0'), 'MIT R2'),
          'F32 bias on - off (report)': mcmp(mr('F32:1'), mr('F32:0'), 'MIT R3')}

    def mlab(c, name):
        if wh(c):
            return f'{name}: withheld (rounding boundary)'
        if c['verdict'] == 'better':
            return f'{name}: 6 tokens clearly better than 11 (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step'
        if c['verdict'] == 'worse':
            return f'{name}: 6 tokens clearly worse than 11 (validation stage)'
        if c['efficiency'] == 'met':
            return f'{name}: 6 tokens meet the efficiency criterion (validation stage) -> a VAL=0 5-seed confirmation is registered as a later step'
        return f'{name}: no basis to switch (validation stage)'
    o['MIT'] = dict(cmp=MB, label_off=mlab(MB['E1 F32-F16 bias off'], 'bias off'), label_on=mlab(MB['E2 F32-F16 bias on'], 'bias on'))
    o['cells'] = {k: {s: {f: C[k][s].get(f) for f in ('mse', 'mae', 'val_f1', 'syn_energy_uJ', 'rho_neo', 'params', 'time_s',
                                                         'best_epoch_val_epochs')} for s in S3} for k in C}
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def rnd(c):
    return 'stable' if c['rounding'] == 'stable' else 'boundary: ' + '; '.join(f"{k} {' / '.join(v)}" for k, v in c['alt'].items())


def er(name, c):
    rs = ' / '.join(f'{v:+.2f}' for v in c['r'])
    eff = f" | {c['efficiency']}" if 'efficiency' in c else ' | -'
    return (f"| {name} | {rs} | {c['R']:+.2f} | {c['lower']} / {c['n']} | {c['verdict']} | {c['margin_mse']:+.4f} / {c['margin_mae']:+.4f} | "
            f"{c['energy_x']:.3f}x | {c['bar']}{eff} | {rnd(c)} |")


def mr_(name, c):
    return (f"| {name} | {' / '.join(f'{v:+.2f}' for v in c['d'])} | {c['mean_d']:+.2f} | {c['verdict']} | {c['energy_x']:.3f}x | "
            f"{c['bar']} | {c['efficiency']} | {rnd(c)} |")


def markdown(o):
    L = [f"# qa17: E18 bounded attention + prefix (ETTh2 H96), P32 / S32 (ETT, MIT-BIH validation stage) (sha {o['sha']})", '',
         f"Gates PASS: {len(o['gates'])} rows, seed 42, each = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['gate'] for g in o['gates'])}). {o['rows']} new rows read; {len(o['weights_sha256'])} run folders checked.", '',
         '## E18 (ETTh2 H96, input 336 = prefix 240 + recent 96, bias on, 3 seeds)', '',
         'Rule: r = MSE_A / MSE_B - 1 per seed; better = R <= -1 % and 3 / 3 seeds; bar = MSE and MAE margins >= 0.001 and energy <= 1.5x.', '',
         '| comparison | r per seed (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |', '|---|---|---|---|---|---|---|---|---|---|']
    E = o['E18']
    L.append(er('A: D83 - D24 (all tokens in attention vs recent only)', E['A']))
    for k, c in E['HU'].items():
        L.append(er(f'HU: {k}', c))
    L.append(er('direct: F - L', E['direct']))
    for k, c in E['report'].items():
        L.append(er(f'report: {k}', c))
    L += ['', f"E18 label: {E['label']}", '', f"order: {E['order']}; practicality: {E['practicality']}", '',
          f"collapsed E18 runs (test MSE and MAE within 0.1 % of the recent-mean forecast): {', '.join(E['degenerate']) or 'none'}", '',
          '## P32 / S32, ETT (input 96; 12 pairs = ETTh2 / ETTm2 x H96 / H720 x 3 seeds)', '',
          'Rule: better = R <= -1 % and >= 8 / 12 lower; bar = 4-cell mean margins >= 0.001 and energy <= 1.5x; efficiency = R <= +0.5 %, '
          '>= 8 / 12 with r <= +1 %, energy <= 0.70x.', '',
          '| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |', '|---|---|---|---|---|---|---|---|---|---|']
    for k, c in o['P32']['cmp'].items():
        L.append(er(k, c))
    L += ['', '| cell (report, 3 seeds) | r per seed (%) | R (%) | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | rounding |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k, c in o['P32']['per_cell'].items():
        L.append(er(k, c))
    L += ['', 'worst cell (report; energy = ratio of the mean energies): ' + '; '.join(f'{m} {k} R {r:+.2f} %'
                                                                                       for m, (k, r) in o['P32']['worst_cell'].items()),
          '', 'collapsed P32 runs: ' + (', '.join(sum(o['P32']['degenerate'].values(), [])) or 'none'), '',
          f"{o['P32']['label_F']}", '', f"{o['P32']['label_D']}", '',
          '## P32 / S32, MIT-BIH validation stage (VAL=1, last-epoch validation macro-F1, 3 seeds)', '',
          'Rule: |mean| >= 0.5 %p and >= 2 / 3 seeds; bar: mean >= +0.1 %p and energy <= 1.5x; efficiency: mean >= -0.2 %p, >= 2 / 3 seeds '
          '>= -0.2 %p, energy <= 0.70x. MIT-BIH energy = syops estimate on the test-file inputs (no labels; Codex W P1-2).', '',
          '| comparison | per seed (%p) | mean | verdict | energy | bar | efficiency | rounding |', '|---|---|---|---|---|---|---|---|']
    for k, c in o['MIT']['cmp'].items():
        L.append(mr_(k, c))
    L += ['', f"MIT-BIH: {o['MIT']['label_off']}; {o['MIT']['label_on']}", '', '## cells', '',
          '| cell | metric per seed (42 / 7 / 2026) | energy uJ (mean) | params | MSE / recent-mean MSE (ETT) |', '|---|---|---|---|---|']
    for k in sorted(o['cells']):
        r = o['cells'][k]
        mk = 'val_f1' if k.startswith('MIT') else 'mse'
        x = NEW.get(k) or STORED[k][0]
        m0 = ' / '.join(f"{float(r[s]['mse']) / MEAN0[(x['ds'], x['pl'])][0]:.3f}" for s in S3) if x['task'] == 'ett' else '-'
        L.append(f"| {k} | {' / '.join(str(r[s][mk]) for s in S3)} | {st.mean(float(r[s]['syn_energy_uJ']) for s in S3):.3f} | "
                 f"{' / '.join(sorted({str(r[s]['params']) for s in S3}))} | {m0} |")
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- registration helpers
def jsonable(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, tuple):
        return [jsonable(a) for a in v]
    if isinstance(v, list):
        return [jsonable(a) for a in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    stop(f'config value of type {type(v).__name__} has no manifest form: {v!r}')


def make_manifest(log_root_, res_root):
    """from the 1-epoch smoke (one run per cell, seed 42, EPOCHS=1, RES / LOG under the smoke folder): config.pt per cell with the
    run-specific keys removed and epoch set to the registered value; run folder / base / tag templates with seed -> {seed} and the
    epoch-1 marks (ETT '+epoch+1+'; MIT-BIH also the runner's '_e1' tag suffix) replaced by the registered epochs"""
    import torch
    cells = {}
    allc = dict(NEW)
    allc.update({k: v[0] for k, v in GATES.items()})
    for k, x in allc.items():
        rp = os.path.join(res_root, x['suite'], 'raw.txt')
        m = [d for d in strict_raw(rp) if match(d, x, epochs=False)]
        if len(m) != 1 or m[0]['seed'] != '42':
            stop(f'smoke {k}: {len(m)} rows in {rp}')
        d = m[0]
        q = d['dir'].split('/')
        if not os.path.realpath(d['dir']).startswith(os.path.realpath(log_root_)):
            stop(f'smoke {k}: run folder outside {log_root_}')
        cfg = torch.load(os.path.join(d['dir'], 'model_state', 'config.pt'), map_location='cpu')
        E = EPOCHS[x['ds'] if x['task'] == 'ett' else 'MITBIH']
        if cfg.get('epoch') != 1 or cfg.get('seed') != 42:
            stop(f'smoke {k}: epoch {cfg.get("epoch")} seed {cfg.get("seed")} (want a 1-epoch seed-42 smoke)')
        c = {kk: jsonable(v) for kk, v in cfg.items() if kk not in RUNSPEC[x['task']]}
        c['epoch'] = E
        rd = q[-2][len(q[-3]) + 1:]
        if x['task'] == 'mit':                             # run_mitbih4.sh: EPOCHS other than 30 adds _e<EPOCHS> to the tag
            if rd.count('_e1+seed42+') != 1:
                stop(f'smoke {k}: no single _e1 tag mark in {rd}')
            rd = rd.replace('_e1+seed42+', '+seed42+')
        if rd.count('+epoch+1+') != 1 or rd.count('seed42') != 1 or q[-1].count('seed42') != 1:
            stop(f'smoke {k}: unexpected folder names {rd} / {q[-1]}')
        rd = rd.replace('+epoch+1+', f'+epoch+{E}+').replace('seed42', 'seed{seed}')
        cells[k] = dict(config=c, run_dir=rd, base=q[-1].replace('seed42', 'seed{seed}'), params=int(d['params']))
    note = ('MODI 2026-12-16 qa17: per registered cell (new conditions and gates), config.pt of the 1-epoch seed-42 smoke run written '
            'by the real runner and training parser at the registering code, without the run-specific keys (runspec, checked against '
            'the row and its folder), epoch set to the registered value; run folder / base name templates ({seed}; MIT-BIH: the smoke '
            "runner's _e1 tag mark removed); parameter count")
    json.dump(dict(note=note, runspec={k: list(v) for k, v in RUNSPEC.items()}, cells=cells), open(MANIFEST, 'w'), indent=1, sort_keys=True)
    print(f'wrote {MANIFEST}: {len(cells)} cells')


def print_hashes():
    for k in STORED:
        rows = load_stored(k, check_hash=False)
        print(f"    {k!r}: '{row_hash(rows, STORED[k][2])}',")
    ns = {}
    for k in STORED:
        x = STORED[k][0]
        if x['task'] == 'ett':
            for d in load_stored(k, check_hash=False).values():
                ns.setdefault((x['ds'], x['pl']), set()).add(d['n'])
    print('NTEST', {k: sorted(v) for k, v in ns.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit (default: the pre-registration tag)')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows, manifest, code at --sha')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the 4 reproduction gates')
    ap.add_argument('--partial', action='store_true', help='during stage 2: the rows so far pass the row / folder / artifact checks')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help='skip the git comparison with f8edac271 (tests)')
    ap.add_argument('--make-manifest', default=None, help='registration: the smoke log root')
    ap.add_argument('--smoke-res', default=None, help='registration: the smoke results root (one raw.txt per suite)')
    ap.add_argument('--print-hashes', action='store_true', help='registration: content hashes of the stored rows and the test-set sizes')
    a = ap.parse_args()
    if a.make_manifest:
        make_manifest(a.make_manifest, a.smoke_res)
        return
    if a.print_hashes:
        print_hashes()
        return
    sha = a.sha or tag_sha()
    if a.partial:
        manifest()
        partial(sha, check_art=not a.no_artifacts)
        return
    if a.precheck or a.gate_only:
        for k in STORED:
            load_stored(k)
        man = manifest()
        for k, c in man['cells'].items():                 # the manifest carries the hand-written registered values
            x = cell(k)
            bad = {kk: (c['config'].get(kk, '<absent>'), v) for kk, v in expect_cfg(x, '42').items()
                   if kk != 'seed' and not same(c['config'].get(kk), v)}
            if bad:
                stop(f'manifest cell {k} differs from the registered values: {bad}')
        if not a.no_code_check:
            code_same(sha)
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored cells load (3 seeds each, registered sha and content), manifest {len(man["cells"])} '
                  'cells = the registered values, ' + ('the code comparison was skipped (--no-code-check)' if a.no_code_check
                                                       else f'code at {sha} = {BASE_SHA} apart from the registered change'))
            return
        g = gates(sha, check_art=not a.no_artifacts)
        print(f'GATE PASS: {len(g)} rows = their stored rows (' + ', '.join(f"{x['gate']} {x['metric']}" for x in g) + f'), sha {sha}')
        return
    o = build(sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
