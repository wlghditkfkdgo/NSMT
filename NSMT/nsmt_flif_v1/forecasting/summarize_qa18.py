"""MODI 2026-12-16 (user request 12-16 afternoon items 1 and 3; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-16; Codex plan audit AC).
Judge of the qa18 pool (scripts/qa18_driver.sh). Self-contained: it reads RESULT rows only (strictly), plus config.pt / the weight files
of the new runs and the gates. ETT only, input 96, relative position bias off (PE 0), final recipe (HWD=10, DROP=0.1), seeds 42 / 7 / 2026.

PS (item 3: a longer patch with more tokens): patch 32 with stride S in STRIDES (S16 = the default patch // 2 path, 6 tokens; S8 / S4 /
S2 / S1 = --token_step S --token_pad 1, 10 / 18 / 34 / 66 tokens), F (pop LIF (나), rd_pop_lif_memd) and D (Spikformer(DE), spkall_lif)
x ETTh2 / ETTm2 x H96 / H720 x 3 seeds, against the final recipe P8 / S4 (24 tokens; stored F8 rows: H96 flif-v1-ett-hdrop0.1h96, H720
flif-v1-ett-hdrop0.1; stored D8 rows: H96 flif-v1-ett-qa17p32, H720 flif-v1-ett-hd01-wo96) and beside the stored qa17 P32 / S32 rows
(4 tokens; report only, judged in qa17). Per stride: T1 F32/S - F8 (the user's question: does the longer patch with more tokens beat the
current tokens), T2 F32/S - D32/S (does the Neocortex add accuracy at the same tokens), T3 D32/S - D8 (report).
SY (item 1: SpikF's temporal synchronization alone, for forecasting performance): --step_loss 1 (training loss = the mean of the T_h = 4
per-step L1 losses against the same target, one head-dropout mask shared by the steps; evaluation on the step mean, unchanged) on the
final recipe P8 / S4: F8y and D8y x the same 4 cells x 3 seeds. S1 F8y - F8, S2 D8y - D8; S3 F8y - D8y and the interaction R(S1) - R(S2)
reported.
Rule (12 pairs = ETTh2 / ETTm2 x H96 / H720 x 3 seeds, same seed and cell): r = MSE_A / MSE_B - 1, R = mean r (%); better = R <= -1 % and
>= 8 / 12 pairs lower; worse = R >= +1 % and >= 8 / 12 higher; else no clear difference. Bar = margins of the 4-cell means (B - A) of MSE
and MAE >= 0.001 each and energy ratio of means <= 1.5. Efficiency criterion (T1 / T3) = R <= +0.5 %, >= 8 / 12 pairs with r <= +1 %,
energy ratio <= 0.70. Per-cell 3-seed readings (R <= -1 % and 3 / 3) are reported only.
Labels (Codex AC P1-3): item 3 -- performance improvement = a valid T1 'better'; a stride is an adoption candidate when T1 passes the bar
and is not 'worse', this eligibility not withheld (a failed comparison whose energy is above 1.5x at every corner is not eligible); several candidates -> the one with the lowest mean validation-loss ratio to F8
(val_loss_best, 12 pairs) is named, only when no stride's candidacy is withheld and its validation order against every other candidate
holds within the printed half unit (common F8 denominator); a candidate is not a new default: the switch needs the registered
confirmation (seeds 123 / 1024 at that stride, 5-seed rule R <= -1 % and >= 16 / 20 pairs, or the bar on the 5-seed means; energy <=
1.5x on both paths) in a later step; no candidate -> 'no eligible adoption candidate -> keep P8 / S4'; the registered mechanism
follow-up (tau controls) is triggered by a valid T1 'better' or bar pass. Neocortex label: claims only over non-withheld strides.
Item 1 (precedence failure / withheld -> worse -> better -> bar only -> no basis) -- S1 better (or bar pass) -> the step loss becomes a
recipe candidate for F; before any paper use every compared arm is re-run with it (registered next step); otherwise no basis.
Recipe failure (Codex AC P1-1 / P1-2): a run whose printed MSE and MAE are both within 0.1 % of the recent-mean forecast (MEAN0), or could
be for a value inside the printed half unit, withholds every comparison that uses it (both arms; per stride, per SY comparison); no
seed is excluded. Predictions of 15:45 are scored by the registered rules (score_predictions; Codex AC P1-4).
Reproduction gates (stage 1, seed 42): F8 ETTh2 H96, D8 ETTh2 H96 and F32 / S32 ETTh2 H96 (the --token_step path), each row
string-identical to its stored row in every field but time_s / sha / dir, and its config.pt = the manifest.
Fail-closed (as summarize_qa17): every raw.txt line is a RESULT line of unique key=value tokens; every row matches exactly one registered
cell (ds / pl / cond / seq_len / pe / patch / stride / sync and no other option), carries exactly the registered field set, the fixed
values, metrics inside their ranges, the registered test-set size, whole-number params / time_s, the registered seeds once each, a run
folder inside its suite (new runs and gates: exactly the registered folder names, qa18_config_manifest.json), the registered parameter
count, one training sha per suite = the registering commit. config.pt of every new run and gate = the manifest cell (every key, value and
type) apart from run-specific keys checked against the row and its folder; the weight files exist (sha256 kept). Stored rows pass the
row checks and equal the content hash fixed at registration. The code at the registering commit differs from 9565bfd18 only in
TRAIN_CHANGED and NONTRAIN (a search for changes outside the registered file list, not a check of those files' content). Each label
(verdict, margin, energy, bar, efficiency) that flips when the printed values move by half their last digit (metric and energy moved
independently, 4 corners) is withheld on its own. New runs and gates (Codex AC P1-5 / P2-11): log[/last]/full_precision.json rounds to
every final+result.csv string, the csv = the RESULT row in every shared column, val_inner.csv holds 4 validations per epoch run with the
best at the row's epoch / step, epochs_run = min(E, best epoch + 11); the data files = the registered sha256 (Codex AC P2-12).
usage (forecasting folder): python summarize_qa18.py [--sha S] [--precheck | --gate-only | --partial] [--no-artifacts] [--no-code-check]
                                                     [--no-data-check]
       python summarize_qa18.py --make-manifest <smoke log root> --smoke-res <smoke results root>   (registration only)
       python summarize_qa18.py --print-hashes                                                     (registration only)
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = ('42', '7', '2026')
POP, SF = 'rd_pop_lif_memd', 'spkall_lif'
BASE_SHA = '9565bfd18'
TAG = 'exp/nsmt-flif-neo-20261216-qa18-prereg'
GE, SPS, SSY = 'flif-v1-ett-qa18-repro', 'flif-v1-ett-qa18pstr', 'flif-v1-ett-qa18sync'
OUTN = 'flif-v1-qa18'
OUTWARD = 1 + 1e-6          # the half unit widened outward (as summarize_qa13_judge, Codex M1 P1)
EPOCHS = {'ETTh2': 100, 'ETTm2': 50}
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('forecast_wrap.py', 'train_forecast.py')} | {
    f'NSMT/nsmt_flif_v1/forecasting/scripts/{f}' for f in ('run_ett_dual.sh', 'run_ett_mixer.sh')}
NONTRAIN = {'NSMT/nsmt_flif_v1/classification/check_qa18_build.py'} | {f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
    'summarize_qa18.py', 'test_summarize_qa18.py', 'qa18_config_manifest.json', 'scripts/qa18_driver.sh', 'scripts/check_qa18_cmd.sh')}
MANIFEST = os.path.join(HERE, 'qa18_config_manifest.json')
FLAGS = []
FULL = {}                   # run folder -> the unrounded values of its full_precision.json (new runs and gates; report only)
STRIDES = ('16', '8', '4', '2', '1')
TOKENS = {'16': 6, '8': 10, '4': 18, '2': 34, '1': 66, '32': 4}   # patch 32, input 96: (96 - 32) / S + 2 (S16: the default path)
DSS, PLS = ('ETTh2', 'ETTm2'), ('96', '720')


class Stop(SystemExit):
    pass


def stop(msg):
    print(f'STOP: {msg}')
    raise Stop(1)


# ---------------------------------------------------------------- cells
def ec(cond, ds, pl, suite, patch=None, stride=None, sync=None):
    return dict(task='ett', cond=cond, ds=ds, pl=pl, suite=suite, seq='96', pe='0', patch=patch, stride=stride, sync=sync)


NEW = {}
for _ds in DSS:
    for _pl in PLS:
        for _s in STRIDES:
            _st = None if _s == '16' else _s
            NEW[f'PS:F32s{_s}:{_ds}:{_pl}'] = ec(POP, _ds, _pl, SPS, patch='32', stride=_st)
            NEW[f'PS:D32s{_s}:{_ds}:{_pl}'] = ec(SF, _ds, _pl, SPS, patch='32', stride=_st)
        NEW[f'SY:F8y:{_ds}:{_pl}'] = ec(POP, _ds, _pl, SSY, sync='1')
        NEW[f'SY:D8y:{_ds}:{_pl}'] = ec(SF, _ds, _pl, SSY, sync='1')
# stored rows the judge reuses: key -> (cell, training sha, seeds)
STORED = {}
for _ds in DSS:
    STORED[f'F8:{_ds}:96'] = (ec(POP, _ds, '96', 'flif-v1-ett-hdrop0.1h96'), '8b386324b', S3)
    STORED[f'F8:{_ds}:720'] = (ec(POP, _ds, '720', 'flif-v1-ett-hdrop0.1'), '1bc86ed99', S3)
    STORED[f'D8:{_ds}:96'] = (ec(SF, _ds, '96', 'flif-v1-ett-qa17p32'), '713b3c335', S3)
    STORED[f'D8:{_ds}:720'] = (ec(SF, _ds, '720', 'flif-v1-ett-hd01-wo96'), '024e4ef91', S3)
    for _pl in PLS:
        STORED[f'F32s32:{_ds}:{_pl}'] = (ec(POP, _ds, _pl, 'flif-v1-ett-qa17p32', patch='32', stride='32'), '713b3c335', S3)
        STORED[f'D32s32:{_ds}:{_pl}'] = (ec(SF, _ds, _pl, 'flif-v1-ett-qa17p32', patch='32', stride='32'), '713b3c335', S3)
# reproduction gates: gate key -> (cell in the gate suite, stored key); seed 42
GATES = {'G:F8:ETTh2:96': (ec(POP, 'ETTh2', '96', GE), 'F8:ETTh2:96'),
         'G:D8:ETTh2:96': (ec(SF, 'ETTh2', '96', GE), 'D8:ETTh2:96'),
         'G:F32s32:ETTh2:96': (ec(POP, 'ETTh2', '96', GE, patch='32', stride='32'), 'F32s32:ETTh2:96')}
# sha256 of the stored rows (the RESULT tokens as written, seeds in S3 order), fixed at registration (--print-hashes)
STORED_HASH = {
    'F8:ETTh2:96': '65669df3b627a62eb44c6f47742d3e11dd6b049d1021ce7c2137fad9f4ea6950',
    'F8:ETTh2:720': 'f4cbb191a57f0fedb8fa3f397dd1ea11b885919376cf58aad27bd281ca0217bd',
    'D8:ETTh2:96': 'd4524b10779cf762718a657f5876f422d66a9348df27fed1800592c635553d87',
    'D8:ETTh2:720': 'd23173459057b9a00a5b07dd96a164384e3c6a9d06b0132a5c736e317aae98fc',
    'F32s32:ETTh2:96': '56cdcd9d4fa264ede64ea8fec41963e8a979080e5e302c5132466b22c0d0a3e1',
    'D32s32:ETTh2:96': 'c2f88644472b22faa1102af1b11f7e060f9927d4f4782ce35a0d6da37167054d',
    'F32s32:ETTh2:720': '277479c027e6732a778d9225e4e24397cd8291b762abed35612f770d5c907cfa',
    'D32s32:ETTh2:720': 'a816ef0e6599ed1ddc8c75eac005e526bcaf761941137a9e8b34bc0f6ada033a',
    'F8:ETTm2:96': 'a42f1dc6f6ec3987357ab8a8d8fcfbc9df7e39e542f7abba67c94a15c8b2c345',
    'F8:ETTm2:720': '2f34e9079479f836036b5973c263ed4d542bac86a764e97af5a64d06f5097ef3',
    'D8:ETTm2:96': '36fbf5597a294c5308e9b8a67fa1c97c5d099350e0ea0706b4e9f5c0e21c31eb',
    'D8:ETTm2:720': 'de048efaf83df1418d8d5792e4d5caaf7b76c4bbc672307f819a9739e6bb457f',
    'F32s32:ETTm2:96': '0808ac8fce9816b0dbdfb97b4a6a64afb923e1e5f9b1a49c3156a2870d701a34',
    'D32s32:ETTm2:96': 'f5735792ab188e95b0311653fcfaae23a0721cddd873025c313d155d29112926',
    'F32s32:ETTm2:720': '809f0565821004566f07a778f16dd3eb0fab9ef39eb1da9b681bcbd9ba49f624',
    'D32s32:ETTm2:720': '259176b42bd80213f3468422a64dd86959f7a638c415575f0892b46afd401c37',
}
# test-set size per (ds, pl), fixed at registration (= summarize_qa17.NTEST)
NTEST = {('ETTh2', '96'): '1871520', ('ETTh2', '720'): '10891440', ('ETTm2', '96'): '7677600', ('ETTm2', '720'): '54437040'}
# test MSE / MAE of the recent-mean forecast (= summarize_qa17.MEAN0): a run within 0.1 % of both is a collapsed run
MEAN0 = {('ETTh2', '96'): (0.352984, 0.387216), ('ETTh2', '720'): (0.450991, 0.460395), ('ETTm2', '96'): (0.229412, 0.307089),
         ('ETTm2', '720'): (0.433103, 0.418852)}
DEGEN_TOL = 1e-3
ETT_ROOT = os.path.join(HERE, 'dataset', 'ETT-small')
STEPS = {('ETTh2', '96', '96'): 133, ('ETTh2', '720', '96'): 123, ('ETTm2', '96', '96'): 538, ('ETTm2', '720', '96'): 528}
PATIENCE = 10               # early stopping: epochs_run = min(E, best_epoch + 1 + PATIENCE) (48 / 48 stored rows; Codex AC P2-11)
# sha256 of the two data files, fixed at registration (Codex AC P2-12; compared at --precheck / --gate-only and in build)
DATA_SHA = {'ETTh2.csv': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
            'ETTm2.csv': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd'}

# ---------------------------------------------------------------- rows
EBASE = ('exp ds pl cond seed mse mae val_loss_best n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ neuron_lif_uJ '
         'neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers kappa last_mse '
         'last_mae best_epoch_val_epochs params time_s seq_len drop wdx vpe hwd pe sha dir').split()
EEXTRA = ('lr', 'wd', 'bs', 'wu', 'emb', 'patch', 'stride', 'tl', 'pt', 'head', 'hrank', 'taulr', 'dhtau', 'dhlr', 'kdw', 'auxs', 'prefix',
          'puse', 'pmode', 'sync')
EPOS = ('mse', 'mae', 'val_loss_best', 'last_mse', 'last_mae', 'syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ',
        'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'total_op_M', 'params_M', 'kappa')
_RAW = {}
ROOTS = {'ett': HERE}                                  # the task folder holding results/ and log/ (tests point it elsewhere)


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
    o = {}
    if x['patch']:
        o['patch'] = x['patch']
    if x['stride']:
        o['stride'] = x['stride']
    if x['sync']:
        o['sync'] = x['sync']
    return o


def match(d, x, epochs=True):
    """the row belongs to cell x: identifying fields and exactly the cell's optional fields"""
    o = opt_fields(x)
    want = dict(ds=x['ds'], pl=x['pl'], cond=x['cond'], seq_len=x['seq'], pe=x['pe'], drop='0.1', hwd='10', wdx='1', vpe='4')
    if any(d.get(k) != v for k, v in want.items()):
        return False
    return all((d.get(k) == o[k]) if k in o else (k not in d) for k in EEXTRA)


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
    want = EBASE + list(opt_fields(x))
    if set(d) != set(want):
        stop(f'{where}: fields differ from the registered set: {sorted(set(d) ^ set(want))[:8]}')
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
    if d['n'] != NTEST.get((x['ds'], x['pl'])):
        stop(f'{where}: n={d["n"]} (registered test-set size {NTEST.get((x["ds"], x["pl"]))})')
    if x['cond'] == SF:
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: no Neocortex)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')


def tag_core(x):
    """the run tag the runner writes: COND + _p<P> + _s<S> + _hwd10 + _sync"""
    return (f'+{x["cond"]}' + (f'_p{x["patch"]}' if x['patch'] else '') + (f'_s{x["stride"]}' if x['stride'] else '') + '_hwd10'
            + ('_sync' if x['sync'] else '') + '+')


def folder_ok(d, x, s):
    """stored rows: the run folder is inside its suite, carries the condition's tag and the seed"""
    p = d.get('dir', '')
    loc = f'/{x["suite"]}/{x["ds"]}/p{x["pl"]}/'
    return (p == os.path.normpath(p) and '/../' not in p and loc in p and (tag_core(x) + f'seed{s}+') in p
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
RUNSPEC = ('seed', 'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'root_path', 'best_val_loss',
           'best_epoch', 'epochs_run')


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        m = json.load(open(MANIFEST))
        want = set(NEW) | set(GATES)
        if set(m) != {'note', 'runspec', 'cells'} or set(m['cells']) != want or m['runspec'] != list(RUNSPEC):
            stop(f'{MANIFEST}: not the registered layout (cells {sorted(set(m.get("cells", {})) ^ want)[:4]})')
        for k, c in m['cells'].items():
            if set(c) != {'config', 'run_dir', 'base', 'params'} or set(c['config']) & set(RUNSPEC):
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
    e = dict(seed=int(s), ssa_pe=0, model='myModel', data=x['ds'], seq_len=96, pred_len=int(x['pl']), epoch=EPOCHS[x['ds']],
             head_dropout=0.1, patch_size=int(x['patch'] or 8), token_step=int(x['stride'] or 0), token_pad=int(bool(x['stride'])),
             head_wd=10.0, val_per_epoch=4, step_loss=int(bool(x['sync'])), prefix_len=0, prefix_use='none', prefix_mode='real')
    if x['cond'] == SF:
        e.update(hippo_ssa=True, hippo_xattn_mode='replace')
    else:
        e.update(hippo_ssa=False, hippo_xattn_mode='query', neo_neuron='pop_lif', neo_readout='memd', neo_memoryless=False,
                 neo_late_fuse=0, neo_qpos=0)
    return e


def folder_exact(d, x, s, k):
    """<suite>/<ds>/p<pl>/<date>/<date>+<run_dir>/<base>, names = the manifest"""
    c = manifest()['cells'][k]
    p = d.get('dir', '')
    q = p.split('/')
    loc = [x['suite'], x['ds'], f'p{x["pl"]}']
    n = len(loc)
    return (p == os.path.normpath(p) and len(q) >= n + 4 and q[-1] == c['base'].replace('{seed}', s)
            and re.fullmatch(r'\d{6}', q[-3]) is not None and q[-2] == q[-3] + '+' + c['run_dir'].replace('{seed}', s)
            and q[-3 - n:-3] == loc)


def best_epoch_problem(d, x):
    """best epoch : best val loss : epochs run : step / steps per epoch -- 0 <= best < run <= registered epochs, the loss =
    val_loss_best, the steps per epoch = the registered batch count, the step one of the 4 validation points"""
    m = re.fullmatch(r'(\d+):(\d+\.\d+):(\d+):(\d+)/(\d+)', d.get('best_epoch_val_epochs', ''))
    if not m:
        return d.get('best_epoch_val_epochs')
    b, loss, run, step, per = int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5])
    want = STEPS.get((x['ds'], x['pl'], x['seq']))
    if not (0 <= b < run <= EPOCHS[x['ds']] and loss == d.get('val_loss_best') and per == want
            and step in {math.ceil(per * j / 4) for j in range(1, 5)}
            and run == min(EPOCHS[x['ds']], b + 1 + PATIENCE)):      # Codex AC P2-11: a normal end (all epochs or the patience)
        return (d['best_epoch_val_epochs'], f'steps/epoch {want}')
    return None


def cfg_problems(cfg, d, x, s, k):
    c = manifest()['cells'][k]
    want = dict(c['config'])
    bad = {}
    keys = set(want) | set(RUNSPEC)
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
    rp = cfg.get('root_path')
    if not (type(rp) is str and rp.rstrip('/').endswith('/nsmt_flif_v1/forecasting/dataset/ETT-small')
            and os.path.realpath(rp) == os.path.realpath(ETT_ROOT)):
        bad['root_path'] = (rp, os.path.realpath(ETT_ROOT))
    bv = cfg.get('best_val_loss')
    if not (type(bv) is float and math.isfinite(bv) and abs(bv - float(d['val_loss_best'])) <= 5e-7 * OUTWARD + 1e-12):
        bad['best_val_loss'] = (bv, d['val_loss_best'])
    be = d['best_epoch_val_epochs'].split(':')
    if not (type(cfg.get('best_epoch')) is int and str(cfg['best_epoch']) == be[0]):
        bad['best_epoch'] = (cfg.get('best_epoch'), be[0])
    if not (type(cfg.get('epochs_run')) is int and str(cfg['epochs_run']) == be[2] and cfg['epochs_run'] <= EPOCHS[x['ds']]):
        bad['epochs_run'] = (cfg.get('epochs_run'), be[2])
    bev = best_epoch_problem(d, x)
    if bev:
        bad['best_epoch_val_epochs'] = bev
    return bad


def artifacts(d, x, s, k, where):
    """the run folder is a real folder below its suite's log folder; config.pt holds the manifest cell; the weight files exist
    (checkpoint.pth = the best-validation weights behind the reported test metrics, best+model.pt = the last epoch); returns sha256"""
    import torch
    root = log_root(x)
    if not under(d['dir'], root) or not under(os.path.join(d['dir'], 'model_state'), root):
        stop(f'{where}: run folder is not a real folder below {root}: {d["dir"]}')
    cp = os.path.join(d['dir'], 'model_state', 'config.pt')
    wps = [os.path.join(d['dir'], 'model_state', f) for f in ('checkpoint.pth', 'best+model.pt')]
    for p in [cp] + wps:
        if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) == 0:
            stop(f'{where}: missing / empty / linked {p}')
    cfg = torch.load(cp, map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, d, x, s, k)
    if bad:
        stop(f'{where}: config.pt differs from the registered cell: {dict(list(bad.items())[:6])}')
    fp = log_checks(d, where, full=True)
    if fp['best']['val_loss_best'] != cfg['best_val_loss'] or fp['last']['val_loss_best'] != cfg['best_val_loss']:
        stop(f'{where}: full_precision.json val_loss_best {fp["best"]["val_loss_best"]!r} != config.pt best_val_loss {cfg["best_val_loss"]!r}')
    FULL[d['dir']] = {w: {k: fp[w][k] for k in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best', 'rho_neo')} for w in fp}
    out = {}
    for wp in wps:
        h = hashlib.sha256()
        with open(wp, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        out[os.path.basename(wp)] = h.hexdigest()
    return out


CSV_COLS = ('mse', 'mae', 'val_loss_best', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ',
            'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo',
            'n_spiking_layers', 'kappa')


def fp_strings(j):
    """the csv strings final_test writes, from the unrounded values of log[/last]/full_precision.json (train_forecast.py)"""
    f6 = lambda v: 'None' if v is None else f'{v:.6f}'        # noqa: E731
    return {'weights': j['weights'], 'mse': f6(j['mse']), 'mae': f6(j['mae']), 'val_loss_best': f6(j['val_loss_best']), 'n': str(j['n']),
            'total_op_M': f"{j['ops'][0] / 1e6:.4f}", 'AC_op_M': f"{j['ops'][1] / 1e6:.4f}", 'MAC_op_M': f"{j['ops'][2] / 1e6:.4f}",
            'params_M': f"{j['params'] / 1e6:.6f}", 'syops_firing_rate': f6(j['syops_firing_rate']), 'syn_energy_uJ': f6(j['syn_energy_uJ']),
            'neuron_lif_uJ': f6(j['neuron_lif_uJ']), 'neuron_model_fft_uJ': f6(j['neuron_model_fft_uJ']),
            'neuron_model_direct_uJ': f6(j['neuron_model_direct_uJ']), 'total_fft_uJ': f6(j['total_fft_uJ']),
            'total_direct_uJ': f6(j['total_direct_uJ']), 'rho_neo': f6(j['rho_neo']), 'rho_hippo': f6(j['rho_hippo']),
            'n_spiking_layers': str(j['n_spiking_layers'])}


def log_checks(d, where, full=False):
    """the RESULT row = the run's own log files (best: log/final+result.csv, every csv column; last: log/last/final+result.csv;
    log/best_epoch.txt). full (new runs and gates, Codex AC P1-5 / P2-11): log[/last]/full_precision.json rounds to the csv strings,
    its val_loss_best is config.pt's best_val_loss (checked in artifacts), and log/val_inner.csv holds the 4 validations of every epoch
    run, in order, with the best one at the row's best epoch / step"""
    import csv
    out = {}
    for sub, wantw in (('', 'best'), ('last', 'last')):
        p = os.path.join(d['dir'], 'log', sub, 'final+result.csv')
        if not os.path.isfile(p) or os.path.islink(p):
            stop(f'{where}: missing / linked {p}')
        rows = list(csv.DictReader(open(p)))
        pairs = [(c, c) for c in CSV_COLS] if wantw == 'best' else [('mse', 'last_mse'), ('mae', 'last_mae')]
        if len(rows) != 1 or rows[0].get('weights') != wantw or any(rows[0].get(a) != d[b] for a, b in pairs):
            stop(f'{where}: {p} does not match the RESULT row')
        if full:
            jp = os.path.join(d['dir'], 'log', sub, 'full_precision.json')
            if not os.path.isfile(jp) or os.path.islink(jp):
                stop(f'{where}: missing / linked {jp}')
            j = json.load(open(jp))
            try:
                fs = fp_strings(j)
            except (KeyError, TypeError, ValueError, IndexError) as e:
                stop(f'{where}: {jp} not the registered layout ({e!r})')
            bad = sorted(k for k, v in fs.items() if k in rows[0] and rows[0][k] != v)
            if bad or fs['weights'] != wantw or not (type(j['mse']) is float and type(j['mae']) is float):
                stop(f'{where}: {jp} does not round to {p}: {[(k, fs[k], rows[0][k]) for k in bad[:4]]}')
            out[wantw] = j
    p = os.path.join(d['dir'], 'log', 'best_epoch.txt')
    if not os.path.isfile(p) or open(p).read().split() != d['best_epoch_val_epochs'].split(':'):
        stop(f'{where}: {p} does not match best_epoch_val_epochs')
    if full:
        b, loss, run, sp = d['best_epoch_val_epochs'].split(':')
        step, per = sp.split('/')
        p = os.path.join(d['dir'], 'log', 'val_inner.csv')
        if not os.path.isfile(p) or os.path.islink(p):
            stop(f'{where}: missing / linked {p}')
        rows = list(csv.DictReader(open(p)))
        marks = [str(math.ceil(int(per) * j / 4)) for j in range(1, 5)]
        want = [(str(e), m_) for e in range(int(run)) for m_ in marks]
        got = [(r.get('epoch'), r.get('step')) for r in rows]
        if got != want or any(r.get('steps_per_epoch') != per for r in rows):
            stop(f'{where}: {p}: {len(rows)} validations (want {len(want)} = {run} epochs x 4, in order)')
        vals = [r['val_loss'] for r in rows]
        at = [r['val_loss'] for r in rows if (r['epoch'], r['step']) == (b, step)]
        if min(vals, key=float) != loss or at != [loss] or min(float(v) for v in vals) != float(loss):
            stop(f'{where}: {p}: best validation {min(vals, key=float)} / at {b}:{step} {at} (want {loss})')
    return out


def new_row_checks(d, x, s, k, sha, where):
    check_row(d, x, where)
    if d.get('sha') != sha:
        stop(f'{where}: training sha {d.get("sha")} (want the registering commit {sha})')
    if not folder_exact(d, x, s, k):
        c = manifest()['cells'][k]
        stop(f'{where}: run folder is not the registered name ({c["run_dir"]} / {c["base"]}): {d.get("dir")}')
    if d['params'] != str(manifest()['cells'][k]['params']):
        stop(f'{where}: params={d["params"]} (registered {manifest()["cells"][k]["params"]})')
    if best_epoch_problem(d, x):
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
    """during stage 2: every row written so far passes the row, folder, config.pt, log and weight-file checks; nothing judged"""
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
    """results folders and the qa_2026* record folders of the two task folders only"""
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
    n = len(strict_raw(raw_path(GATES['G:F8:ETTh2:96'][0])))
    if n != len(GATES):
        stop(f'{GE}: {n} rows, want {len(GATES)}')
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
        out.append(dict(gate=gk, stored=STORED[key][0]['suite'], stored_sha=r['sha'], fields=len(g) - len(free), metric=g['mse'],
                        weights_sha256=wsha))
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
             margin='pass' if acc else 'not met', energy='<= 1.5x' if ex <= 1.5 else '> 1.5x',
             bar='pass' if (acc and ex <= 1.5) else ('energy over' if acc else 'below'))
    o['eligible'] = 'yes' if (o['bar'] == 'pass' and v != 'worse') else 'no'
    if eff:
        ok_ = sum(v_ <= 0.01 for v_ in r)
        o['efficiency'] = 'met' if (R <= 0.5 and ok_ >= need and ex <= 0.70) else 'not met'
        o['within_1pct'] = ok_
    return o


def ecmp(A, B, where, need, eff=False, failed=(), groups=None):
    """A - B on MSE over the paired rows (lists of row dicts, same order), with the rounding check (4 corners: metric and energy moved
    independently by half their last printed digit). Codex AC P1-1 / P1-2: 'held' = the labels that flip (each label withheld on its
    own: verdict, margin, energy, bar, eligible = bar pass and not worse, efficiency); 'failed' = the collapsed / possibly collapsed
    runs of either arm (the whole
    comparison withheld); groups = [(cell name, pair indices)] -> per-cell R and the worst cell (report, Codex AC P2-13)"""
    g = lambda R, k: [float(d[k]) for d in R]              # noqa: E731
    h = lambda R, k: [half(d[k]) for d in R]               # noqa: E731
    ma, mb, aa, ab, ea, eb = g(A, 'mse'), g(B, 'mse'), g(A, 'mae'), g(B, 'mae'), g(A, 'syn_energy_uJ'), g(B, 'syn_energy_uJ')
    o = _ett(ma, mb, aa, ab, ea, eb, need, eff)
    labs = ('verdict', 'margin', 'energy', 'bar', 'eligible') + (('efficiency',) if eff else ())
    bad, alts = set(), {l: {o[l]} for l in labs}
    for sm, se in itertools.product((1, -1), (1, -1)):
        alt = _ett([x + sm * y for x, y in zip(ma, h(A, 'mse'))], [x - sm * y for x, y in zip(mb, h(B, 'mse'))],
                   [x + sm * y for x, y in zip(aa, h(A, 'mae'))], [x - sm * y for x, y in zip(ab, h(B, 'mae'))],
                   [x + se * y for x, y in zip(ea, h(A, 'syn_energy_uJ'))], [x - se * y for x, y in zip(eb, h(B, 'syn_energy_uJ'))], need, eff)
        bad |= {l for l in labs if alt[l] != o[l]}
        for l in labs:
            alts[l].add(alt[l])
    o['alt'] = {l: sorted(v) for l, v in alts.items() if len(v) > 1}
    o['held'] = sorted(bad)
    o['failed'] = list(failed)
    o['rounding'] = 'stable' if not bad else 'rounding boundary: ' + ', '.join(sorted(bad)) + ' flip within the output rounding (withheld)'
    if bad:
        FLAGS.append(f'{where}: {", ".join(sorted(bad))}')
    if groups:
        o['cell_R'] = {nm: st.mean(o['r'][i] for i in idx) for nm, idx in groups}
        o['worst'] = max(o['cell_R'].items(), key=lambda kv: kv[1])
    o['where'] = where
    return o


def held(c, lab):
    """the label is not a decision: a recipe failure in either arm, or the label flips within the output rounding"""
    return bool(c['failed']) or lab in c['held']


def wh(c):
    return bool(c['failed']) or bool(c['held'])


def degenerate(d, x):
    """Codex AC P1-2: 'collapsed' = both printed MSE and MAE within DEGEN_TOL (0.1 %) of the recent-mean forecast (MEAN0, registered
    constants); 'possibly collapsed (rounding)' = not that, but both within it for some value inside the printed half unit (fail-closed:
    treated as a failure); None otherwise"""
    m0, a0 = MEAN0[(x['ds'], x['pl'])]

    def gaps(k, ref):
        v, hv = float(d[k]), half(d[k])
        near = 0. if v - hv <= ref <= v + hv else min(abs(v - hv - ref), abs(v + hv - ref)) / ref
        return abs(v / ref - 1), near
    (em, nm), (ea, na) = gaps('mse', m0), gaps('mae', a0)
    if em <= DEGEN_TOL and ea <= DEGEN_TOL:
        return 'collapsed'
    if nm <= DEGEN_TOL and na <= DEGEN_TOL:
        return 'possibly collapsed (rounding)'
    return None


RECIPE_FAIL = ('withheld: recipe failure (collapsed or possibly collapsed run(s) at the recent-mean forecast: {}) -> no decision from '
               'this comparison; no seed excluded; the recipe is examined and re-registered')


def vratio(A, B):
    """mean over the pairs of val_loss_best_A / val_loss_best_B - 1 (%), the validation score used to name one candidate"""
    return 100 * st.mean(float(a['val_loss_best']) / float(b['val_loss_best']) - 1 for a, b in zip(A, B))


def vr_diff_bounds(A1, A2, B):
    """Codex AC P1-2: bounds of vratio(A1, B) - vratio(A2, B) = 100 mean((a1 - a2) / b) (%) when every printed val_loss_best moves
    within its half unit (A1, A2 and the common F8 denominator independently; each pair term is monotone in both, so its extremes
    are at the corners)"""
    lo = hi = 0.
    for a, c, b in zip(A1, A2, B):
        x, hx = float(a['val_loss_best']) - float(c['val_loss_best']), half(a['val_loss_best']) + half(c['val_loss_best'])
        bv, hb = float(b['val_loss_best']), half(b['val_loss_best'])
        q = [(x + sx * hx) / (bv + sb * hb) for sx in (1, -1) for sb in (1, -1)]
        lo += min(q)
        hi += max(q)
    return 100 * lo / len(B), 100 * hi / len(B)


def why_held(c, labs):
    if c['failed']:
        return 'recipe failure: ' + ', '.join(c['failed'])
    return ' / '.join(l for l in labs if l in c['held']) + ' within the output rounding'


def cand_state(c):
    """Codex AC P1-2 / P1-3: adoption candidate = bar pass and not worse, the eligibility itself not withheld (it can hold while the
    verdict alone flips between 'better' and 'no clear difference'). A comparison with a recipe failure is withheld, unless its energy
    ratio is above 1.5x at every rounding corner (then no accuracy outcome makes it a candidate: not eligible)"""
    if c['failed']:
        if c['energy'] == '> 1.5x' and 'energy' not in c['held']:
            return 'not eligible (energy > 1.5x; accuracy withheld: recipe failure)'
        return 'withheld (recipe failure)'
    if 'eligible' in c['held']:
        return 'withheld (rounding boundary)'
    return 'eligible' if c['eligible'] == 'yes' else 'not eligible'


def ps_label(T1, vr, vbounds):
    """item 3 (Codex AC P1-3): performance improvement = a valid T1 'better'; adoption candidate = cand_state 'eligible'; the one
    candidate for the 5-seed confirmation = the eligible stride with the lowest validation-loss ratio, named only when no stride's
    candidacy is withheld and its validation order against every other candidate holds within the printed half unit; mechanism
    follow-up = a valid T1 'better' or a valid bar pass. Returns (label, state)."""
    cs = {s: cand_state(T1[s]) for s in STRIDES}
    elig = [s for s in STRIDES if cs[s] == 'eligible']
    wcand = [s for s in STRIDES if cs[s].startswith('withheld')]
    better = [s for s in STRIDES if not held(T1[s], 'verdict') and T1[s]['verdict'] == 'better']
    eff = [s for s in STRIDES if not held(T1[s], 'efficiency') and T1[s]['efficiency'] == 'met']
    effw = [s for s in STRIDES if held(T1[s], 'efficiency')]
    follow = [s for s in STRIDES if s in better or (not held(T1[s], 'bar') and T1[s]['bar'] == 'pass')]
    named, name_state, parts = None, None, []
    S_ = lambda L: 'S' + ', S'.join(L)                    # noqa: E731
    if elig:
        best = min(elig, key=lambda s: (vr[s], STRIDES.index(s)))
        flips = [s for s in elig if s != best and vbounds(best, s)[1] >= 0]
        if wcand:
            name_state = f'withheld (candidacy withheld at {S_(wcand)})'
        elif flips:
            name_state = f'withheld (the validation order of S{best} and {S_(flips)} flips within the printed half unit)'
        else:
            named, name_state = best, 'named'
        parts.append(f"adoption candidate(s) P32 / {S_(elig)} (bar pass, not worse); "
                     + (f"named by validation: P32 / S{best} ({TOKENS[best]} tokens, validation-loss ratio {vr[best]:+.3f} %) -> not a new "
                        "default: the registered confirmation comes first (seeds 123 / 1024 at that stride, 20 pairs: R <= -1 % and >= 16 / 20 "
                        "lower, or the bar on the 5-seed means; energy <= 1.5x on both paths)" if named else f'candidate name {name_state}'))
    elif wcand:
        parts.append(f'no eligible adoption candidate among the decided strides; candidacy withheld at {S_(wcand)} -> P8 / S4 stays; '
                     'no adoption decision at the withheld stride(s)')
    else:
        parts.append('no eligible adoption candidate -> keep P8 / S4')
    for s in better:
        if cs[s] != 'eligible':
            parts.append(f"clearly better than P8 / S4 at S{s} (performance improvement), not an adoption candidate there "
                         f"(bar {T1[s]['bar'] if not held(T1[s], 'bar') else 'withheld'}, energy {T1[s]['energy_x']:.3f}x)")
    if [s for s in better if cs[s] == 'eligible']:
        parts.append(f"clearly better than P8 / S4 at {S_([s for s in better if cs[s] == 'eligible'])} (performance improvement)")
    if eff:
        parts.append(f"efficiency criterion met at {S_(eff)} (comparable accuracy at <= 0.70x energy; no accuracy claim)")
    if effw:
        parts.append(f"efficiency withheld at {S_(effw)}")
    if follow:
        parts.append(f"registered mechanism follow-up (tau controls) triggered at {S_(follow)}")
    for s in STRIDES:
        if wh(T1[s]):
            parts.append(f"S{s} withheld: {why_held(T1[s], T1[s]['held'])}")
    return '; '.join(parts), dict(cand=cs, eligible=elig, named=named, name_state=name_state, better=better, efficiency_met=eff,
                                  efficiency_withheld=effw, followup=follow)


def neo_label(T2):
    """item 3, the Neocortex at the same tokens (T2 F32/S - D32/S per stride; Codex AC P1-3: claims only over non-withheld strides)"""
    ok = [s for s in STRIDES if not held(T2[s], 'verdict')]
    hv = [s for s in STRIDES if held(T2[s], 'verdict')]
    b = [s for s in ok if T2[s]['verdict'] == 'better']
    w = [s for s in ok if T2[s]['verdict'] == 'worse']
    p = [s for s in STRIDES if not held(T2[s], 'bar') and T2[s]['bar'] == 'pass']
    if b:
        out = [f"F better than D at S{', S'.join(b)} ({', '.join(str(TOKENS[s]) for s in b)} tokens)"]
    elif not ok:
        out = ['no decision: the T2 verdict is withheld at every patch-32 stride']
    elif hv:
        out = ['F not clearly better than D at any non-withheld patch-32 stride']
    else:
        out = ['F not clearly better than D at any patch-32 stride']
    if w:
        out.append(f"F worse than D at S{', S'.join(w)}")
    if p:
        out.append(f"bar passed (F vs D) at S{', S'.join(p)}")
    for s in STRIDES:
        if wh(T2[s]):
            out.append(f"S{s} withheld: {why_held(T2[s], T2[s]['held'])}")
    return '; '.join(out), dict(better=b, worse=w, bar_pass=p, verdict_withheld=hv)


def sy_label(c, name):
    """item 1 (Codex AC P1-3 precedence): failure / withheld -> worse -> better -> bar only -> no basis. Returns (label, state)."""
    if c['failed']:
        return f'{name}: ' + RECIPE_FAIL.format(', '.join(c['failed'])), 'withheld'
    if held(c, 'verdict') or held(c, 'bar'):
        return f"{name}: withheld ({why_held(c, ('verdict', 'bar'))})", 'withheld'
    if c['verdict'] == 'worse':
        return f'{name}: the step loss is clearly worse -> not used', 'worse'
    if c['verdict'] == 'better':
        return ((f'{name}: the step loss is clearly better' + (' and passes the adoption bar' if c['bar'] == 'pass' else f" (bar {c['bar']})")
                 + ' -> a recipe candidate; before any paper use every compared arm is re-run with it (registered next step)'), 'better')
    if c['bar'] == 'pass':
        return (f'{name}: adoption bar only (no clear difference) -> a weak recipe candidate; before any paper use every compared arm is '
                're-run with it'), 'bar only'
    return f'{name}: no basis to use the step loss (no clear difference, bar not passed)', 'no basis'


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float('nan')


# ---------------------------------------------------------------- predictions (15:45, sha256 3b3e6767...; scoring rules: Codex AC P1-4)
PRED_T1 = {'P1': ('16', 0.20, 0.40, 'met'), 'P2': ('8', 0.35, 0.60, 'met'), 'P3': ('4', 0.70, 1.00, 'not met'),
           'P4': ('2', 1.2, 1.8, 'not met'), 'P5': ('1', 2.5, 3.5, 'not met')}


def score_predictions(o):
    """each ID 1 point, right only when every stated condition holds (range ends included; a stated strict inequality wins);
    an ID that uses a withheld label (recipe failure or rounding) is excluded from the denominator and counted"""
    P, S = o['PS'], o['SY']
    out = {}

    def put(pid, ok, uses, why):
        ex = [c['where'] for c, labs in uses if c['failed'] or any(l in c['held'] for l in labs)]
        out[pid] = dict(result='excluded' if ex else ('right' if ok else 'wrong'), why=why + (f" [withheld: {', '.join(ex)}]" if ex else ''))
    for pid, (s, lo, hi, eff) in PRED_T1.items():
        c = P['T1'][s]
        ok = (c['verdict'] == 'no clear difference' and c['bar'] == 'below' and c['efficiency'] == eff and lo <= c['energy_x'] <= hi
              and (pid != 'P3' or c['energy_x'] > 0.70) and (pid != 'P5' or c['R'] > 0))
        put(pid, ok, [(c, ('verdict', 'bar', 'efficiency'))],
            f"T1 S{s}: {c['verdict']}, R {c['R']:+.3f} %, bar {c['bar']}, efficiency {c['efficiency']}, energy {c['energy_x']:.3f}x")
    stt = P['state']
    ex6 = [s for s in STRIDES if stt['cand'][s].startswith('withheld')] + stt['efficiency_withheld']
    out['P6'] = dict(result='excluded' if ex6 else ('right' if not stt['eligible'] and set(stt['efficiency_met']) == {'16', '8'} else 'wrong'),
                     why=f"eligible {stt['eligible']}, efficiency met {stt['efficiency_met']}" + (f' [withheld at S{ex6}]' if ex6 else ''))
    put('P7', all(P['T2'][s]['verdict'] == 'no clear difference' and P['T2'][s]['bar'] == 'below' and 0.95 <= P['T2'][s]['energy_x'] <= 1.10
                  for s in STRIDES), [(P['T2'][s], ('verdict', 'bar')) for s in STRIDES],
        '; '.join(f"S{s} {P['T2'][s]['verdict']} / {P['T2'][s]['bar']} / {P['T2'][s]['energy_x']:.3f}x" for s in STRIDES))
    sn = P['state_neo']
    ok8 = [s for s in STRIDES if s not in sn['verdict_withheld']]
    if ok8:
        out['P8'] = dict(result='wrong' if sn['better'] else 'right',
                         why=f"T2 better at {sn['better'] or 'no'} non-withheld stride (judged over S{', S'.join(ok8)})")
    else:
        out['P8'] = dict(result='excluded', why='T2 verdict withheld at every stride')
    put('P9', all(P['T3'][s]['verdict'] == 'no clear difference' for s in STRIDES), [(P['T3'][s], ('verdict',)) for s in STRIDES],
        '; '.join(f"S{s} {P['T3'][s]['verdict']}" for s in STRIDES))
    put('P10', P['T1']['1']['R'] > P['T1']['16']['R'], [(P['T1']['1'], ()), (P['T1']['16'], ())],
        f"R(T1, S1) {P['T1']['1']['R']:+.4f} vs R(T1, S16) {P['T1']['16']['R']:+.4f}")
    fr = [m for m in ('F32s1', 'F32s16') if P['degenerate'][m]]
    out['P11'] = dict(result='excluded' if fr else ('right' if P['neo_rate']['F32s1'] > P['neo_rate']['F32s16'] else 'wrong'),
                      why=f"rho_neo F32/S1 {P['neo_rate']['F32s1']:.6f} vs F32/S16 {P['neo_rate']['F32s16']:.6f}" + (f' [failure: {fr}]' if fr else ''))
    for pid, k in (('P12', 'S1 F8y - F8'), ('P13', 'S2 D8y - D8')):
        c = S['cmp'][k]
        put(pid, c['verdict'] == 'no clear difference' and c['bar'] == 'below' and 0.95 <= c['energy_x'] <= 1.05, [(c, ('verdict', 'bar'))],
            f"{k}: {c['verdict']}, bar {c['bar']}, energy {c['energy_x']:.3f}x")
    put('P14', S['state_F'] == 'no basis' and S['state_D'] == 'no basis',
        [(S['cmp']['S1 F8y - F8'], ('verdict', 'bar')), (S['cmp']['S2 D8y - D8'], ('verdict', 'bar'))],
        f"F {S['state_F']}, D {S['state_D']}")
    put('P15', abs(S['interaction_R']) < 1, [(S['cmp']['S1 F8y - F8'], ()), (S['cmp']['S2 D8y - D8'], ())],
        f"interaction {S['interaction_R']:+.4f} %p")
    n = {k: sum(v['result'] == k for v in out.values()) for k in ('right', 'wrong', 'excluded')}
    return dict(items=out, **n)


# ---------------------------------------------------------------- build
def data_check():
    """Codex AC P2-12: the two data files = the registered sha256"""
    out = {}
    for f, want in DATA_SHA.items():
        p = os.path.join(ETT_ROOT, f)
        if not os.path.isfile(p):
            stop(f'missing {p}')
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
                h.update(b)
        if h.hexdigest() != want:
            stop(f'{p}: sha256 {h.hexdigest()[:16]} (registered {want[:16]})')
        out[f] = want
    return out


def build(sha, check_code=True, check_art=True, check_data=True):
    del FLAGS[:]
    FULL.clear()
    if check_code:
        code_same(sha)
    dsha = data_check() if check_data else None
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
    o = dict(sha=sha, data_sha256=dsha, gates=G, rows=sum(len(v) for v in Nw.values()), weights_sha256=W)
    keys = [(ds, pl) for ds in DSS for pl in PLS]
    groups = [(f'{ds} H{pl}', [3 * i + j for j in range(3)]) for i, (ds, pl) in enumerate(keys)]

    def key(m, ds, pl):
        pre = 'PS:' if m.startswith(('F32s', 'D32s')) and not m.endswith('s32') else 'SY:' if m.endswith('y') else ''
        return f'{pre}{m}:{ds}:{pl}'

    def pr(m):                                             # 12 rows, (ds, pl) then seed order
        return [C[key(m, ds, pl)][s] for ds, pl in keys for s in S3]

    def xc(m, ds, pl):
        k = key(m, ds, pl)
        return k, (NEW.get(k) or STORED[k][0])
    models = [f'F32s{s}' for s in STRIDES] + [f'D32s{s}' for s in STRIDES] + ['F8', 'D8', 'F32s32', 'D32s32', 'F8y', 'D8y']
    DEGC = {(m, ds, pl): [f'{m}:{ds}:{pl} seed {q} ({z})' for q in S3 for z in [degenerate(C[xc(m, ds, pl)[0]][q], xc(m, ds, pl)[1])] if z]
            for m in models for ds, pl in keys}
    DEG = {m: sum((DEGC[(m, ds, pl)] for ds, pl in keys), []) for m in models}

    def cmp_(a, b, where, eff=False):
        return ecmp(pr(a), pr(b), where, need=8, eff=eff, failed=DEG[a] + DEG[b], groups=groups)

    def cell_cmp(a, b, ds, pl, where):
        return ecmp([C[key(a, ds, pl)][q] for q in S3], [C[key(b, ds, pl)][q] for q in S3], where, need=3,
                    failed=DEGC[(a, ds, pl)] + DEGC[(b, ds, pl)])
    # PS
    T1 = {s: cmp_(f'F32s{s}', 'F8', f'PS T1 F32/S{s}-F8', eff=True) for s in STRIDES}
    T2 = {s: cmp_(f'F32s{s}', f'D32s{s}', f'PS T2 F32/S{s}-D32/S{s}') for s in STRIDES}
    T3 = {s: cmp_(f'D32s{s}', 'D8', f'PS T3 D32/S{s}-D8', eff=True) for s in STRIDES}
    REP = {'F32/S32 - F8 (qa17, report)': cmp_('F32s32', 'F8', 'PS report F32/S32-F8', eff=True),
           'F32/S32 - D32/S32 (qa17, report)': cmp_('F32s32', 'D32s32', 'PS report F32/S32-D32/S32'),
           'F8 - D8 (report)': cmp_('F8', 'D8', 'PS report F8-D8')}
    for s in STRIDES:                                      # Codex AC P2-13: against the stored P32 / S32 (no new training)
        REP[f'F32/S{s} - F32/S32 (report)'] = cmp_(f'F32s{s}', 'F32s32', f'PS report F32/S{s}-F32/S32')
    vr = {s: vratio(pr(f'F32s{s}'), pr('F8')) for s in STRIDES}
    vb = lambda s1, s2: vr_diff_bounds(pr(f'F32s{s1}'), pr(f'F32s{s2}'), pr('F8'))   # noqa: E731
    per = {f'T1 S{s} {ds} H{pl}': cell_cmp(f'F32s{s}', 'F8', ds, pl, f'PS cell T1 S{s} {ds} H{pl}') for s in STRIDES for ds, pl in keys}
    toks = [TOKENS[s] for s in STRIDES]
    trend = dict(tokens=toks, R_T1=[T1[s]['R'] for s in STRIDES], R_T2=[T2[s]['R'] for s in STRIDES],
                 energy_T1=[T1[s]['energy_x'] for s in STRIDES], spearman_tokens_R_T1=spearman(toks, [T1[s]['R'] for s in STRIDES]),
                 spearman_tokens_R_T2=spearman(toks, [T2[s]['R'] for s in STRIDES]))
    neo_rate = {m: st.mean(float(C[xc(m, ds, pl)[0]][q]['rho_neo']) for ds, pl in keys for q in S3)
                for m in [f'F32s{s}' for s in STRIDES] + ['F32s32', 'F8']}
    lab, stt = ps_label(T1, vr, vb)
    labn, sttn = neo_label(T2)
    o['PS'] = dict(T1=T1, T2=T2, T3=T3, report=REP, val_ratio=vr, per_cell=per, degenerate=DEG, trend=trend, neo_rate=neo_rate,
                   label=lab, state=stt, label_neo=labn, state_neo=sttn)
    # SY
    S = {'S1 F8y - F8': cmp_('F8y', 'F8', 'SY S1 F8y-F8'), 'S2 D8y - D8': cmp_('D8y', 'D8', 'SY S2 D8y-D8'),
         'S3 F8y - D8y (report)': cmp_('F8y', 'D8y', 'SY S3 F8y-D8y')}
    sper = {f'{m} {ds} H{pl}': cell_cmp(a, b, ds, pl, f'SY cell {m} {ds} H{pl}')
            for m, a, b in (('F8y-F8', 'F8y', 'F8'), ('D8y-D8', 'D8y', 'D8')) for ds, pl in keys}
    lf, sf = sy_label(S['S1 F8y - F8'], 'pop LIF (나)')
    ld, sd = sy_label(S['S2 D8y - D8'], 'Spikformer(DE)')
    o['SY'] = dict(cmp=S, per_cell=sper, degenerate={m: DEG[m] for m in ('F8y', 'D8y', 'F8', 'D8')},
                   interaction_R=S['S1 F8y - F8']['R'] - S['S2 D8y - D8']['R'],
                   interaction_withheld=bool(S['S1 F8y - F8']['failed'] or S['S2 D8y - D8']['failed']),
                   label_F=lf, state_F=sf, label_D=ld, state_D=sd)
    o['predictions'] = score_predictions(o)
    o['cells'] = {k: {s: {f: C[k][s].get(f) for f in ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ', 'rho_neo', 'params', 'time_s',
                                                         'best_epoch_val_epochs')} for s in S3} for k in C}
    o['full_precision'] = dict(FULL)                       # new runs and gates (report only; the judge reads the printed values)
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def lab_(c, l):
    if l not in c:
        return '-'
    if c['failed']:
        return f'{c[l]} (withheld: failure)'
    if l in c['held']:
        return f"withheld ({' / '.join(c['alt'][l])})"
    return c[l]


def er(name, c):
    rs = ' / '.join(f'{v:+.2f}' for v in c['r'])
    eff = lab_(c, 'efficiency') + (f" (worst {c['worst'][0]} {c['worst'][1]:+.2f} %)" if 'efficiency' in c and 'worst' in c else '')
    w = ('failure: ' + ', '.join(c['failed'])) if c['failed'] else (', '.join(c['held']) if c['held'] else '-')
    return (f"| {name} | {rs} | {c['R']:+.2f} | {c['lower']} / {c['n']} | {lab_(c, 'verdict')} | {c['margin_mse']:+.4f} / {c['margin_mae']:+.4f} | "
            f"{lab_(c, 'margin')} | {c['energy_x']:.3f}x ({lab_(c, 'energy')}) | {lab_(c, 'bar')} | {eff} | {w} |")


HDR = ['| comparison | r per pair (%) | R (%) | A lower | verdict | margin MSE / MAE | margin >= 0.001 | energy (<= 1.5x) | bar | '
       'efficiency (worst cell R) | withheld |', '|---|---|---|---|---|---|---|---|---|---|---|']


def markdown(o):
    L = [f"# qa18: patch 32 with more tokens (stride 16 / 8 / 4 / 2 / 1) and SpikF temporal synchronization alone, ETT input 96 (sha {o['sha']})",
         '', f"Gates PASS: {len(o['gates'])} rows, seed 42, each = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['gate'] for g in o['gates'])}). {o['rows']} new rows read; {len(o['weights_sha256'])} run folders checked; data "
         + ('sha256 = registered.' if o.get('data_sha256') else 'not checked.'), '',
         'Rule (12 pairs = ETTh2 / ETTm2 x H96 / H720 x 3 seeds): better = R <= -1 % and >= 8 / 12 lower; bar = 4-cell mean margins of MSE '
         'and MAE >= 0.001 and energy <= 1.5x; efficiency = R <= +0.5 %, >= 8 / 12 with r <= +1 %, energy <= 0.70x. A label that flips '
         'within the output rounding, or any label of a comparison with a collapsed run, is shown as withheld.', '',
         '## PS: patch 32, stride S (tokens 6 / 10 / 18 / 34 / 66) vs the final recipe P8 / S4 (24 tokens)', ''] + HDR
    P = o['PS']
    for s in STRIDES:
        L.append(er(f'T1 F32/S{s} ({TOKENS[s]} tok) - F8', P['T1'][s]))
    for s in STRIDES:
        L.append(er(f'T2 F32/S{s} - D32/S{s} ({TOKENS[s]} tok)', P['T2'][s]))
    for s in STRIDES:
        L.append(er(f'T3 D32/S{s} ({TOKENS[s]} tok) - D8 (report)', P['T3'][s]))
    for k, c in P['report'].items():
        L.append(er(k, c))
    t = P['trend']
    L += ['', f"validation-loss ratio F32/S - F8 (%): " + ', '.join(f"S{s} {P['val_ratio'][s]:+.3f}" for s in STRIDES),
          f"trend (report): tokens {t['tokens']}; R(T1) {[round(v, 2) for v in t['R_T1']]}; R(T2) {[round(v, 2) for v in t['R_T2']]}; "
          f"energy(T1) {[round(v, 3) for v in t['energy_T1']]}; Spearman(tokens, R T1) {t['spearman_tokens_R_T1']:+.2f}, "
          f"(tokens, R T2) {t['spearman_tokens_R_T2']:+.2f}",
          'Neocortex firing rate (rho_neo, 12-run mean): ' + ', '.join(f'{m} {v:.4f}' for m, v in P['neo_rate'].items()), '',
          'candidacy per stride: ' + ', '.join(f"S{s} {P['state']['cand'][s]}" for s in STRIDES), '',
          f"item 3 label: {P['label']}", '', f"Neocortex at the same tokens: {P['label_neo']}", '',
          'collapsed runs: ' + (', '.join(sum(P['degenerate'].values(), [])) or 'none'), '', '### per cell (report, 3 seeds)', ''] + HDR
    for k, c in P['per_cell'].items():
        L.append(er(k, c))
    S = o['SY']
    L += ['', '## SY: temporal synchronization alone (--step_loss 1) on P8 / S4', ''] + HDR
    for k, c in S['cmp'].items():
        L.append(er(k, c))
    L += ['', f"interaction R(S1) - R(S2) (report): {S['interaction_R']:+.2f} %p" + (' (withheld: recipe failure)' if S['interaction_withheld'] else ''),
          '', f"item 1 label: {S['label_F']}; {S['label_D']}", '',
          'collapsed runs: ' + (', '.join(sum(S['degenerate'].values(), [])) or 'none'), '', '### per cell (report, 3 seeds)', ''] + HDR
    for k, c in S['per_cell'].items():
        L.append(er(k, c))
    pz = o['predictions']
    L += ['', f"## predictions (15:45, scored by the registered rules): right {pz['right']} / {pz['right'] + pz['wrong']}, "
          f"excluded {pz['excluded']}", '', '| ID | result | basis |', '|---|---|---|']
    for k, v in pz['items'].items():
        L.append(f"| {k} | {v['result']} | {v['why']} |")
    L += ['', '## cells', '', '| cell | MSE per seed (42 / 7 / 2026) | energy uJ (mean) | params | MSE / recent-mean MSE |', '|---|---|---|---|---|']
    for k in sorted(o['cells']):
        r = o['cells'][k]
        x = NEW.get(k) or STORED[k][0]
        m0 = ' / '.join(f"{float(r[s]['mse']) / MEAN0[(x['ds'], x['pl'])][0]:.3f}" for s in S3)
        L.append(f"| {k} | {' / '.join(str(r[s]['mse']) for s in S3)} | {st.mean(float(r[s]['syn_energy_uJ']) for s in S3):.3f} | "
                 f"{' / '.join(sorted({str(r[s]['params']) for s in S3}))} | {m0} |")
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- registration helpers
def jsonable(v):
    if type(v).__name__ == 'device':
        return {'__device__': str(v)}
    if isinstance(v, (tuple, list)):
        return [jsonable(a) for a in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    stop(f'config value of type {type(v).__name__} has no manifest form: {v!r}')


def make_manifest(log_root_, res_root):
    """from the 1-epoch smoke (one run per cell, seed 42, EPOCHS=1, RES / LOG under the smoke folder): config.pt per cell with the
    run-specific keys removed and epoch set to the registered value; run folder / base templates with seed -> {seed} and the epoch-1
    mark replaced by the registered epochs"""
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
        E = EPOCHS[x['ds']]
        if cfg.get('epoch') != 1 or cfg.get('seed') != 42:
            stop(f'smoke {k}: epoch {cfg.get("epoch")} seed {cfg.get("seed")} (want a 1-epoch seed-42 smoke)')
        c = {kk: jsonable(v) for kk, v in cfg.items() if kk not in RUNSPEC}
        c['epoch'] = E
        rd = q[-2][len(q[-3]) + 1:]
        if rd.count('+epoch+1+') != 1 or rd.count('seed42') != 1 or q[-1].count('seed42') != 1:
            stop(f'smoke {k}: unexpected folder names {rd} / {q[-1]}')
        rd = rd.replace('+epoch+1+', f'+epoch+{E}+').replace('seed42', 'seed{seed}')
        cells[k] = dict(config=c, run_dir=rd, base=q[-1].replace('seed42', 'seed{seed}'), params=int(d['params']))
    note = ('MODI 2026-12-16 qa18: per registered cell (new conditions and gates), config.pt of the 1-epoch seed-42 smoke run written '
            'by the real runner and training parser at the registering code, without the run-specific keys (runspec, checked against '
            'the row and its folder), epoch set to the registered value; run folder / base name templates ({seed}); parameter count')
    json.dump(dict(note=note, runspec=list(RUNSPEC), cells=cells), open(MANIFEST, 'w'), indent=1, sort_keys=True)
    print(f'wrote {MANIFEST}: {len(cells)} cells')


def print_hashes():
    for k in STORED:
        rows = load_stored(k, check_hash=False)
        print(f"    {k!r}: '{row_hash(rows, STORED[k][2])}',")
    ns = {}
    for k in STORED:
        x = STORED[k][0]
        for d in load_stored(k, check_hash=False).values():
            ns.setdefault((x['ds'], x['pl']), set()).add(d['n'])
    print('NTEST', {k: sorted(v) for k, v in ns.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit (default: the pre-registration tag)')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows, manifest, code at --sha')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the 3 reproduction gates')
    ap.add_argument('--partial', action='store_true', help='during stage 2: the rows so far pass the row / folder / artifact checks')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help='skip the git comparison with 9565bfd18 (tests)')
    ap.add_argument('--no-data-check', action='store_true', help='skip the data sha256 comparison (tests)')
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
        if not a.no_data_check:
            data_check()
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored cells load (3 seeds each, registered sha and content), manifest {len(man["cells"])} '
                  'cells = the registered values, ' + ('the code comparison was skipped (--no-code-check)' if a.no_code_check
                                                       else f'code at {sha} = {BASE_SHA} apart from the registered change')
                  + (', the data check was skipped (--no-data-check)' if a.no_data_check else ', data sha256 = registered (ETTh2.csv, ETTm2.csv)'))
            return
        g = gates(sha, check_art=not a.no_artifacts)
        print(f'GATE PASS: {len(g)} rows = their stored rows (' + ', '.join(f"{x['gate']} {x['metric']}" for x in g) + f'), sha {sha}')
        return
    o = build(sha, check_code=not a.no_code_check, check_art=not a.no_artifacts, check_data=not a.no_data_check)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
