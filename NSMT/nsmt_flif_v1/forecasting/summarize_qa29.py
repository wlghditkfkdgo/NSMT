"""MODI 2026-12-23 (qa29 X1; to be pre-registered in docs/MODI_PROJECT_LOG.md). MIT-BIH judge of the qa29 pool (scripts/qa29_driver.sh):
SpikeWeave-inspired Q/K routing from the Neocortex (a local ablation, not a SpikeWeave reproduction). Self-contained: it reads RESULT
rows only (strictly), plus config.pt / the weight file of the new runs. Helpers follow summarize_qa16.py (same rules, same checks).

Stored protocol (VAL=0; key f1 = last-epoch test macro-F1; 11 tokens = patch 32 / stride 16; no relative position bias; seeds 42 / 7 /
2026 / 123 / 1024; the 5-seed rule of this log: better / worse = |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign, else no clear
difference; adoption bar = mean >= +0.1 %p and syops energy <= 1.5x, reported separately). Models:
  F    pop LIF (나) = graded direct query q = q_bn(last Neocortex layer's reset-before soma membrane), Hippocampus K / V; stored
  Qs   spike-projected query q = q_lif(q_bn(q_linear(s))), s = the last Neocortex layer's soma spikes copied to every T_h step,
       Hippocampus K / V (rd_pop_lif_spk = the options of the pre-11-27 base nsmt4q_pop_lif_msn_sde); new
  QKs  Qs + keys from the same spikes k = k_lif(k_bn(k_linear(s))) (the Hippocampus keys replaced; same modules, same T_h schedule),
       Hippocampus V (rd_pop_lif_spk_nqk, --neo_key_neo 1); new
  B    spike readout through BatchNorm only q = q_bn(s) (N50 'spkd'), 3 seeds, stored; report only
  Qs*  the stored Qs rows (nsmt4q_pop_lif_msn_sde, flif-v1-mitbih-r1, 546d16ba5), 3 seeds; report only (reproduction note)
Registered comparisons: C1 F - Qs (graded direct query vs spike-projected query, keys from the Hippocampus), C2 Qs - QKs (Q-only vs
Q+K routing, spike-projected; positive = Q-only better), C3 F - QKs (our Q-only graded routing vs the SW-inspired spike Q/K routing).
Report only (3 seeds 42 / 7 / 2026, rule |mean| >= 0.5 %p and >= 2 of 3): F - B, B - Qs (BN-only spike readout vs projection + query
neuron on the same spikes; B's rows were trained at another commit), and the Qs reproduction note (new Qs rows of seeds 42 / 7 / 2026
vs Qs*: every field but cond / time_s / sha / dir).
Registered metric (Codex BB P2-1): d_s = 100 (f1_A,s - f1_B,s) %p, f1 = the RESULT f1 = last-epoch test macro-F1 (6 decimals);
E = mean_s(syn_energy_uJ_A) / mean_s(syn_energy_uJ_B) (2 decimals; syops synaptic energy). Ties (d_s = 0) count for neither direction.
Bars, separate indicators: bar A = mean d >= +0.1 %p and E <= 1.5; bar B (reverse) = mean d <= -0.1 %p and 1 / E <= 1.5.
Readings: shown (better), reversed (worse), bar only (no clear difference, bar A passed), reverse bar only (no clear difference,
bar B passed), not shown; 'shown' is a 5-seed accuracy verdict, a bar is an adoption indicator only (no accuracy claim from it).
Registered labels: readout_label (C1), routing_label (C2), topology_label (C3; C3 = C1 + C2 seed by seed, not independent evidence).
Reproduction gate (stage 1): F0 seed 42, string-identical to its stored row in every field but time_s / sha / dir.
Fail-closed: every raw.txt line is a RESULT line of unique key=value tokens; every new row matches exactly one registered condition
(cond / lr / val / pe / epochs, no token options), carries exactly the registered field set, the fixed values, metrics inside their
ranges, whole-number params / time_s, the registered seeds once each, its run folder = the registered name inside its suite, the
registered parameter count, one training sha = the registering commit; config.pt of every new run holds exactly the manifest keys with
the registered values and types (qa29_config_manifest.json + the switches) and run-specific keys that agree with the row and its
folder; the weight file exists (sha256 kept); log/best_log_0.csv holds epochs 0..29 and its last row agrees with the RESULT test
values, log/final+result.csv holds one row that agrees with every RESULT metric / energy / n_test / params value (Codex BB P1-1; the
gate run too, its config.pt = the manifest with neo_readout 'memd'). The stored rows pass the same row checks and equal the content
hash fixed at registration (STORED_HASH). The code at the registering commit differs from BASE_SHA only in TRAIN_CHANGED, whose files
must have exactly the reviewed contents TRAIN_BLOBS (git blob ids; Codex BB P1-3: the base point and the allowed diff are both kept),
and NONTRAIN (the qa29 judges, tests, drivers, checkers; and, exactly listed, the non-training files other streams added between
BASE_SHA and the integrated tree INT_SHA, which the training path does not load: check_qa29_build.py b8). Rounding (Codex BB P1-2): the printed f1 (6 decimals) and syn_energy_uJ (2 decimals)
are exact decimals; each true value lies within half a unit of its last digit; the 4 corners (all d moved together by the F1 bound,
the two energies moved apart by theirs) are evaluated in exact rational arithmetic; a comparison whose verdict, bar A or bar B differs
at any corner is 'withheld' (status, reading and label; no registered label is drawn).
usage (forecasting folder): python summarize_qa29.py [--cls C --out O --sha S] [--precheck | --gate-only] [--no-artifacts]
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
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = ('42', '7', '2026')
N2 = ('123', '1024')
S5 = S3 + N2
NEED = {5: 4, 3: 2}
POP = 'rd_pop_lif_memd'
QS, QK = 'rd_pop_lif_spk', 'rd_pop_lif_spk_nqk'
QS_OLD, SPKD = 'nsmt4q_pop_lif_msn_sde', 'rd_pop_lif_spkd'
BASE_SHA = '6dd0070fc'
TAG = 'exp/nsmt-flif-neo-20261223-qa29-prereg'
GM, ST = 'flif-v1-mitbih-qa29-repro', 'flif-v1-mitbih-qa29t'
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
DEC = {'f1': 6, 'syn_energy_uJ': 2}                       # printed decimals of the two judged values (Codex BB P1-2; exact, no widening)
OUTN = 'flif-v1-qa29'
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'layers.py', 'model.py', 'config.py', 'load_model.py', 'scripts/run_mitbih4.sh')}
NONTRAIN_QA29 = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('check_qa29_build.py', 'check_qa29_reload.py')} | {
    f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
        'summarize_qa29.py', 'test_summarize_qa29.py', 'scripts/qa29_driver.sh', 'scripts/check_qa29_cmd.sh', 'qa29_config_manifest.json',
        'make_qa29_manifest.py')}
# MODI 2026-12-23 (qa29 integration, prereg_draft section 10 step 1): the integrated tree is INT_SHA (exp/nsmt-flif-neo tip: qa28 X+
# 0545eeaa8, qa26 / qa24 31639178c) + the qa29 change. Between BASE_SHA and INT_SHA, below NSMT/nsmt_flif_v1 and NSMT/scripts, other
# streams only ADDED these 19 files (no file changed; every TRAIN_CHANGED blob at INT_SHA = its BASE_SHA blob). Exact paths, no glob;
# none is referenced by a base-commit file, and the training path loads none of them (check_qa29_build.py b8); the test checks that
# this list = git diff --name-status BASE_SHA INT_SHA (all 'A'). BASE_SHA is kept, so the registered diff stays BASE_SHA -> TRAIN_BLOBS.
INT_SHA = '31639178c'
OTHER_NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'check_e18br_paths.py', 'check_state_iv.py', 'e18br_eval.py', 'qa26_ckpt_manifest.json', 'qint_eval_x0m.py', 'state_iv.py',
    'test_e18br_judge.py', 'test_qint_eval_x0m.py', 'test_xplus.py', 'test_xplus_judge.py', 'train_xplus.py', 'xplus_data.py',
    'xplus_eval.py', 'scripts/check_qa24_driver.sh', 'scripts/check_qa28_cmd.sh', 'scripts/qa24_x0m_run.sh', 'scripts/qa26_driver.sh',
    'scripts/qa28_xplus_driver.sh', 'scripts/run_xplus.sh')}
NONTRAIN = NONTRAIN_QA29 | OTHER_NONTRAIN
# git blob ids of the TRAIN_CHANGED files as reviewed (Codex BB P1-3): the registered diff = BASE_SHA -> these contents. Written by
# `git hash-object` on the qa29 worktree (6dd0070fc + qa29); re-computed on the integrated tree (INT_SHA + qa29, prereg_draft section
# 10 step 1, 2026-12-23): the same five ids
TRAIN_BLOBS = {
    'NSMT/nsmt_flif_v1/classification/layers.py': '19a03208f5d6666ba9408e1b54e9554d9f2b9322',
    'NSMT/nsmt_flif_v1/classification/model.py': '96ddc4dc2783160aa744ca9c3255f825ac6e0d57',
    'NSMT/nsmt_flif_v1/classification/config.py': 'c313d9cd8bcae2d887fa520e60440aae299682f0',
    'NSMT/nsmt_flif_v1/classification/load_model.py': 'f7fa980337b91e43b7b10087b7d6da2fab75cc52',
    'NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh': '498e1eb1fef420af9daf9e2a6f1de104a74545d9',
}
MANIFEST = os.path.join(HERE, 'qa29_config_manifest.json')
# parameter count of every condition (F stored rows; Qs = F + q_linear 384 x 384 = 147,456, kept with the spike readout; QKs = Qs:
# no new module, k_linear only reads another input)
PARAMS = {POP: 1083264, QS: 1230720, QK: 1230720, QS_OLD: 1230720, SPKD: 1083264}
FLAGS = []


class Stop(SystemExit):
    pass


def stop(msg):
    print(f'STOP: {msg}')
    raise Stop(1)


def sp(cond, pe='0'):
    return dict(cond=cond, pe=pe, val='0')


# stored rows the judge reuses: key -> list of (suite, condition, training sha, seeds)
STORED = dict(
    F0=[('flif-v1-mitbih-rd', sp(POP), 'ebcf18399', S3), ('flif-v1-mitbih-qa15t', sp(POP), '6de61f99b', N2)],
    QsOld=[('flif-v1-mitbih-r1', sp(QS_OLD), '546d16ba5', S3)],
    B0=[('flif-v1-mitbih-rdo', sp(SPKD), '6ea4f79c1', S3)],
)
STORED_SEEDS = dict(F0=S5, QsOld=S3, B0=S3)
# new rows: suite -> key -> (condition, seeds)
NEW = {ST: {'Qs': (sp(QS), S5), 'QKs': (sp(QK), S5)}}
# reproduction gate: (condition of the gate row, stored key, suite); seed 42
GATES = ((sp(POP), 'F0', GM),)
NUMF = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'syn_energy_uJ', 'firing_rate', 'rho_hippo', 'rho_neo', 'n_test', 'params', 'time_s')
BASEKEYS = ('exp cond dataset seed lr val overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 acc1 acc2 acc3 acc4 '
            'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_test syn_energy_uJ '
            'firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir').split()
UNIT = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'rho_hippo', 'rho_neo')               # fractions in [0, 1]
POSF = ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syn_energy_uJ')
FIXED = dict(exp='nsmt_flif_v1_cls', alpha='0.5', lr_final='0', n_test='32833', dataset='MITBIH', wdx='1', aux='0', pe='0')
FORBID = ('_asm', '_wu', '_kd', '_pt', '_teps', '_ntrep', '_lpad', '_ts', '_ni', '_nfh', '_tshuf', '_abn', '_axl', '_hp', '_fh', '_nomem',
          '_nqu', '_nlf', '_nqpos', '_mtq', '_nshuf', '_mbval', '_tp', '_ap', '_bd', '_ltau', '_dh', '_nc')
_RAW = {}


# ---------------------------------------------------------------- reading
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


def match(d, x):
    want = dict(cond=x['cond'], lr='0.01', dataset='MITBIH', wdx='1', val=x['val'], pe=x['pe'], epochs='30', epochs_run='30')
    if any(d.get(k) != v for k, v in want.items()):
        return False
    return all(k not in d for k in EXTRA)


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


def check_row(d, x, where):
    if 'val_f1' in d:
        stop(f'{where}: val_f1 on a val=0 row')
    if set(d) != set(BASEKEYS):
        stop(f'{where}: fields differ from the registered set: {sorted(set(d) ^ set(BASEKEYS))[:8]}')
    for k in NUMF:
        fnum(d, k, where)
    for k, v in FIXED.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (want {v})')
    for k in UNIT:
        if not 0 <= fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    if not fnum(d, 'f1', where) > 0:
        stop(f'{where}: f1={d["f1"]} outside (0, 1]')
    for k in POSF:
        if fnum(d, k, where) <= 0:
            stop(f'{where}: energy {k}={d[k]} <= 0')
    if not 0 < fnum(d, 'firing_rate', where) <= 100:
        stop(f'{where}: firing_rate={d["firing_rate"]} outside (0, 100] %')
    for k in ('params', 'time_s', 'n_test'):
        if not re.fullmatch(r'[1-9]\d*', d[k]):
            stop(f'{where}: {k}={d[k]} is not a positive whole number')
    if d['params'] != str(PARAMS[x['cond']]):
        stop(f'{where}: params={d["params"]} (registered {PARAMS[x["cond"]]})')


def tag_of(x):
    return f"{x['cond']}_lr0.01_v{x['val']}_wdx"


def base_name(x, s):
    """the exact run folder name the code writes (config.py _iso) for a condition of this judge: memd / spkd carry _nro<readout>,
    the spike readout none; QKs carries _nkey (after _ng1, before _nresms)"""
    c = x['cond']
    nro = {POP: '_nromemd', SPKD: '_nrospkd'}.get(c, '')
    return (f"seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1" + ('_nkey' if c == QK else '')
            + f'_nresms_nalif_psi0.5{nro}_wdx')


def run_dir_re(x, s):
    return (r'\d{6}\+' + re.escape(f'{tag_of(x)}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384'
                                   '+num_heads+8+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn'))


def folder_exact(d, x, suite, s):
    """.../<suite>/MITBIH/<date>/<date>+<tag>+seed<s>+...+epoch+30+lr+0.01+gating+attn/<base_name>, nothing else"""
    p = d.get('dir', '')
    q = p.split('/')
    b = '_' + (q[-1] if q else '') + '_'
    return (p == os.path.normpath(p) and '/../' not in p and len(q) >= 6 and q[-1] == base_name(x, s)
            and re.fullmatch(run_dir_re(x, s), q[-2]) is not None and re.fullmatch(r'\d{6}', q[-3]) is not None
            and q[-2].startswith(q[-3] + '+') and q[-4] == 'MITBIH' and q[-5] == suite and not any(m in b for m in FORBID))


def under(p, root):
    """p is a real folder below root: no link on the way, the resolved path inside the resolved root"""
    rp, rr = os.path.realpath(p), os.path.realpath(root)
    return os.path.isdir(p) and rp == os.path.abspath(p) and os.path.commonpath([rp, rr]) == rr and rp != rr


def row_hash(rows, seeds):
    h = hashlib.sha256()
    for s in seeds:
        h.update((' '.join(f'{k}={v}' for k, v in rows[s].items()) + '\n').encode())
    return h.hexdigest()


# sha256 of the stored rows the judge reuses (the RESULT tokens as written, seeds in the listed order); F0 = the qa16 registered hashes
STORED_HASH = {
    ('F0', 'flif-v1-mitbih-rd'): '16f6e8701c8229cd1b5523ba469641882148304428cb3fd30e58082de0187269',
    ('F0', 'flif-v1-mitbih-qa15t'): '338937e9c6eb89f165c8f1b72994aaf06237b486858ad2ffba2b3dc28ecb50db',
    ('QsOld', 'flif-v1-mitbih-r1'): '4598d2cd79d26063fe2134f594c1e12a17fd2757de9e6317e16c344fc3e79e78',
    ('B0', 'flif-v1-mitbih-rdo'): 'a9f1f076fdc2e7bbd6d6ae3bf19803a9b8aa34a8dc53aef745f21138eede6eb4',
}


def load_part(cls, key, suite, x, sha, seeds):
    out = {}
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        if not match(d, x):
            continue
        s = d.get('seed')
        where = f'{suite} {x["cond"]} seed {s} (stored {key})'
        if s not in seeds:
            stop(f'{where}: unexpected seed (want {list(seeds)})')
        if s in out:
            stop(f'{where}: duplicate seed')
        check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want {sha})')
        if not folder_exact(d, x, suite, s):
            stop(f'{where}: run folder is not the registered name ({base_name(x, s)}): {d.get("dir")}')
        out[s] = d
    if set(out) != set(seeds):
        stop(f'{suite} {x["cond"]} (stored {key}): seeds {sorted(out)} (want {list(seeds)})')
    hk = (key, suite)
    if hk not in STORED_HASH:
        stop(f'stored {key} {suite}: no content hash registered')
    if row_hash(out, seeds) != STORED_HASH[hk]:
        stop(f'{suite} {x["cond"]} (stored {key}): the rows differ from the content fixed at registration (hash {row_hash(out, seeds)[:12]})')
    return out


def load_stored(cls, key):
    out = {}
    for suite, x, sha, seeds in STORED[key]:
        part = load_part(cls, key, suite, x, sha, seeds)
        if set(part) & set(out):
            stop(f'stored {key}: a seed in two parts')
        out.update(part)
    if set(out) != set(STORED_SEEDS[key]):
        stop(f'stored {key}: seeds {sorted(out)} (want {list(STORED_SEEDS[key])})')
    return out


def load_new(cls, suite, sha):
    specs = NEW[suite]
    out = {k: {} for k in specs}
    seen = set()
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        s = d.get('seed')
        where = f'{suite} {d.get("cond")} seed {s} pe {d.get("pe")}'
        m = [k for k, (x, _) in specs.items() if match(d, x)]
        if len(m) != 1:
            stop(f'{where}: unexpected row ({len(m)} registered conditions match)')
        k = m[0]
        x, seeds = specs[k]
        if s not in seeds:
            stop(f'{where}: unexpected seed (registered {list(seeds)})')
        if s in out[k]:
            stop(f'{where}: duplicate seed')
        check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want the registering commit {sha})')
        if not folder_exact(d, x, suite, s):
            stop(f'{where}: run folder is not the registered name (suite {suite}, tag {tag_of(x)}, {base_name(x, s)}): {d.get("dir")}')
        if os.path.realpath(d['dir']) in seen:
            stop(f'{where}: run folder used twice')
        seen.add(os.path.realpath(d['dir']))
        out[k][s] = d
    for k, (x, seeds) in specs.items():
        if set(out[k]) != set(seeds):
            stop(f'{suite} {k}: seeds {sorted(out[k])} (want {list(seeds)})')
    return out


PROTO = dict(lr=0.01, max_lr=0.005, batch_size=512, epoch=30, scheduler='cosine', warm_up_epoch=0, lr_warmup=-1.0, weight_decay=0.0001,
             wd_exclude_1d=1, cls_head_dropout=0.0, head_wd=None, seq_len=187, embed_dim=384, num_heads=8, num_layers=1,
             time_num_layers=2, hippo_T=4, token_shuffle=False, crop_tokens=0, attn_scale_mult=1.0, neo_kd_w=0.0, head_pool='mean',
             pos_emb=False, keep_ratio=0.15, model='myModel', mitbih_val=False, patch_size=32, token_step=0, token_pad=0, token_lpad=0,
             neo_shuffle=False, neo_trep=0, neuron_all='lif', ssa_pe=0, hippo_ssa=False, hippo_xattn=True, hippo_xattn_mode='query',
             neo_neuron='pop_lif', neo_readout='spike', neo_res='ms', alpha=0.0, pop_taus='4,8,16,32', neo_memoryless=False,
             neo_query_u0=0, neo_late_fuse=0, neo_qpos=0, neo_mtq='none', neo_grad=1.0, pop_soma_init=0.5, aux_past='none')


# config.pt keys in which a judged run differs from the manifest base (= the QKs / Qs config) beyond the delta (Codex BB P1-1): the F
# gate run reads the reset-before membrane (rd_pop_lif_memd); everything else is the same (check_qa29_cmd.sh k3: Qs vs F only in
# neo_readout)
MANIFEST_EXC = {POP: dict(neo_readout='memd'), QS: {}, QK: {}}


def expect_cfg(x, s):
    e = dict(PROTO)
    e.update(seed=int(s), neo_key_neo=(1 if x['cond'] == QK else 0), **MANIFEST_EXC[x['cond']])
    return e


def same(g, v):
    """value and type (Codex U P1-2: 1.0 is not 1, True is not 1); lists element by element; a device by its string"""
    if isinstance(v, dict) and set(v) == {'__device__'}:
        return type(g).__name__ == 'device' and str(g) == v['__device__']
    if isinstance(v, list):
        return type(g) is list and len(g) == len(v) and all(same(a, b) for a, b in zip(g, v))
    return type(g) is type(v) and g == v


_MAN = {}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        m = json.load(open(MANIFEST))
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'neo_key_neo'} \
                or set(m['runspec']) != {'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params'} \
                or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


def delta_of(x, s):
    return dict(seed=int(s), neo_key_neo=int(x['cond'] == QK))


def cfg_problems(cfg, d, x, s):
    """everything config.pt of a new run must hold: exactly the manifest keys, base + delta values (strict type), the hand-written
    registered subset (expect_cfg), and run-specific keys that agree with the row and its folder"""
    m = manifest()
    want = dict(m['base'])
    want.update(delta_of(x, s))
    want.update(MANIFEST_EXC[x['cond']])
    bad = {}
    keys = set(want) | set(m['runspec'])
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    for k, v in list(want.items()) + list(expect_cfg(x, s).items()):
        if k not in cfg or not same(cfg[k], v):
            bad[k] = (cfg.get(k, '<absent>'), v)
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and f'/MITBIH/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
    mp = cfg.get('model_params')
    if not (type(mp) is int and mp == PARAMS[x['cond']] and str(mp) == d['params']):
        bad['model_params'] = (mp, PARAMS[x['cond']], d['params'])
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    return bad


# RESULT fields that log/final+result.csv repeats with the same string (test.py writes both from the same values)
FR_SAME = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'f1_0', 'f1_1', 'f1_2',
           'f1_3', 'f1_4', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ',
           'rho_neo', 'rho_hippo', 'n_test')
# the last row of log/best_log_0.csv (VAL=0: the per-epoch evaluation is the test set) against the RESULT test values
BL_SAME = (('val_f1', 'f1'), ('val_tot_acc', 'overall_acc'), ('val_acc', 'average_acc'), ('val_pre', 'precision'))


def csv_rows(p):
    """a real (not linked) comma-separated file: (rows as dicts, header); None if absent"""
    if not (os.path.isfile(p) and not os.path.islink(p) and os.path.realpath(p) == os.path.abspath(p)):
        return None
    L = [ln.rstrip('\n') for ln in open(p) if ln.strip()]
    if not L:
        return [], []
    head = [x.strip() for x in L[0].split(',')]
    return [dict(zip(head, [x.strip() for x in ln.split(',')])) for ln in L[1:]], head


def csv_problems(d):
    """the run's own files against the RESULT row (Codex BB P1-1): best_log_0.csv epochs 0..29 and its last row; final+result.csv one
    row with the same metric / energy / n_test / params values"""
    bad = []
    lg = os.path.join(d['dir'], 'log')
    b = csv_rows(os.path.join(lg, 'best_log_0.csv'))
    if b is None:
        return ['no real log/best_log_0.csv']
    rows, head = b
    if [r.get('epoch') for r in rows] != [str(i) for i in range(30)] or any(len(r) != len(head) for r in rows):
        bad.append(f'best_log_0.csv epochs {[r.get("epoch") for r in rows][:3]}..{[r.get("epoch") for r in rows][-2:]} (want 0..29)')
    elif any(rows[-1].get(a) != d[k] for a, k in BL_SAME):
        bad.append('best_log_0.csv last epoch != RESULT ' + str({a: (rows[-1].get(a), d[k]) for a, k in BL_SAME if rows[-1].get(a) != d[k]}))
    f = csv_rows(os.path.join(lg, 'final+result.csv'))
    if f is None:
        return bad + ['no real log/final+result.csv']
    rows, head = f
    if len(rows) != 1 or len(rows[0]) != len(head):
        return bad + [f'final+result.csv has {len(rows)} rows (want 1)']
    r = rows[0]
    want = {k: d[k] for k in FR_SAME}
    want.update(energy=f"{d['syn_energy_uJ']} uJ", firing_rate=f"{d['firing_rate']} %", capacity=f"{int(d['params']) / 1e6:.4f} M",
                shuffle_replay='False')
    diff = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
    if diff:
        bad.append(f'final+result.csv != RESULT: {dict(list(diff.items())[:4])}')
    return bad


def artifacts(d, x, s, where, root):
    """the run folder is a real folder below its suite's log folder; config.pt holds the registered values (the manifest, the
    switches and MANIFEST_EXC); the weight file exists; best_log_0.csv / final+result.csv agree with the row; returns the weights' sha256"""
    import torch
    if not under(d['dir'], root) or not under(os.path.join(d['dir'], 'model_state'), root):
        stop(f'{where}: run folder is not a real folder below {root}: {d["dir"]}')
    cp = os.path.join(d['dir'], 'model_state', 'config.pt')
    wp = os.path.join(d['dir'], 'model_state', 'best+model.pt')
    for p in (cp, wp):
        if not os.path.isfile(p) or os.path.islink(p) or os.path.getsize(p) == 0:
            stop(f'{where}: missing / empty / linked {p}')
    cfg = torch.load(cp, map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, d, x, s)
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {dict(list(bad.items())[:6])}')
    cb = csv_problems(d)
    if cb:
        stop(f'{where}: the run files disagree with the RESULT row: {cb[:3]}')
    h = hashlib.sha256()
    with open(wp, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def outside_change(files):
    """changed paths (below NSMT/nsmt_flif_v1, NSMT/scripts) that are neither text results, analysis records, nor registered files"""
    return [f for f in files if '/results/' not in f and '/qa_2026' not in f and f not in NONTRAIN and f not in TRAIN_CHANGED]


def blob_problems(blob_of):
    """TRAIN_CHANGED files whose content (git blob id, from blob_of(path)) is not the reviewed one in TRAIN_BLOBS"""
    if set(TRAIN_BLOBS) != TRAIN_CHANGED:
        return [f'TRAIN_BLOBS keys != TRAIN_CHANGED: {sorted(set(TRAIN_BLOBS) ^ TRAIN_CHANGED)[:4]}']
    return [f for f in sorted(TRAIN_CHANGED) if blob_of(f) != TRAIN_BLOBS[f]]


def code_same(sha):
    """the code at sha = BASE_SHA apart from TRAIN_CHANGED (with exactly the reviewed contents TRAIN_BLOBS) and NONTRAIN"""
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', '-C', top, 'diff', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    ch = outside_change(r.stdout.split())
    if ch:
        stop(f'code at {sha} differs from {BASE_SHA} outside the registered change: {ch[:6]}')

    def blob(f):
        q = subprocess.run(['git', '-C', top, 'rev-parse', f'{sha}:{f}'], capture_output=True, text=True)
        return q.stdout.strip() if q.returncode == 0 else None
    bad = blob_problems(blob)
    if bad:
        stop(f'code at {sha}: registered training files differ from the reviewed contents (TRAIN_BLOBS): {bad[:6]}')
    return True


def tag_sha():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'pre-registration tag {TAG} not found (pass --sha)')
    return r.stdout.strip()


FREE = {'time_s', 'sha', 'dir'}


def gates(cls, sha):
    ROWS_GATE.clear()
    out = []
    for su in sorted({g[2] for g in GATES}):
        n = len(strict_raw(os.path.join(cls, su, 'raw.txt')))
        if n != sum(g[2] == su for g in GATES):
            stop(f'{su}: {n} rows, want {sum(g[2] == su for g in GATES)}')
    for x, key, su in GATES:
        rows = strict_raw(os.path.join(cls, su, 'raw.txt'))
        m = [d for d in rows if match(d, x)]
        if len(m) != 1 or m[0].get('seed') != '42':
            stop(f'{su}: {len(m)} rows for {x["cond"]} (want 1, seed 42)')
        g, r = m[0], load_stored(cls, key)['42']
        where = f'gate {x["cond"]}'
        check_row(g, x, where)
        if g.get('sha') != sha:
            stop(f'{where}: sha {g.get("sha")} (want the registering commit {sha})')
        if not folder_exact(g, x, su, '42'):
            stop(f'{where}: run folder is not the registered name (suite {su}, {base_name(x, "42")}): {g.get("dir")}')
        if set(g) != set(r):
            stop(f'{where}: fields differ from the stored row: {sorted(set(g) ^ set(r))}')
        diff = sorted(k for k in g if k not in FREE and g[k] != r[k])
        if diff:
            stop(f'{where}: differs from the stored row in {diff[:8]} ({ {k: (g[k], r[k]) for k in diff[:4]} })')
        out.append(dict(cond=x['cond'], stored=STORED[key][0][0], stored_sha=r['sha'], fields=len(g) - len(FREE), f1=g['f1'],
                        suite=su, dir=g['dir']))
        ROWS_GATE[(su, x['cond'])] = (x, g)
    return out


ROWS_GATE = {}


def gate_artifacts(cls):
    """config.pt (manifest + MANIFEST_EXC), weights and CSV files of the gate run (Codex BB P1-1); returns {dir: weights sha256}"""
    W = {}
    for (su, c), (x, g) in sorted(ROWS_GATE.items()):
        W[g['dir']] = artifacts(g, x, '42', f'gate {c}', os.path.join(cls, '..', 'log', su))
    return W


def repro_note(new, old):
    """report only: the new Qs rows (rd_pop_lif_spk) of seeds 42 / 7 / 2026 vs the stored Qs rows (nsmt4q_pop_lif_msn_sde, 546d16ba5):
    the same training options (the runner aliases; tag / folder names differ), so every field but cond / time_s / sha / dir is compared"""
    res = {}
    for s in S3:
        a, b = new[s], old[s]
        diff = sorted(k for k in set(a) | set(b) if k not in FREE | {'cond'} and a.get(k) != b.get(k))
        res[s] = dict(equal=not diff, fields=len(set(a) - FREE - {'cond'}), diff={k: (a.get(k), b.get(k)) for k in diff[:6]})
    n = sum(r['equal'] for r in res.values())
    txt = (f'the new Qs rows equal the stored Qs rows (flif-v1-mitbih-r1, 546d16ba5) in every field but cond / time_s / sha / dir for '
           f'{n} / 3 seeds' + ('' if n == 3 else ' (differences: ' + '; '.join(f'seed {s} {r["diff"]}' for s, r in res.items()
                                                                            if not r['equal']) + ')'))
    return dict(per_seed=res, n_equal=n, text=txt)


# ---------------------------------------------------------------- statistics
def exact(sv, key, where):
    """a printed value as an exact rational: f1 with exactly 6 decimals, syn_energy_uJ with exactly 2 (Codex BB P1-2)"""
    if not re.fullmatch(r'\d+\.\d{%d}' % DEC[key], sv):
        stop(f'{where}: {key}={sv} is not a plain decimal with {DEC[key]} decimals')
    return Fr(sv)


HALF = {k: Fr(1, 2 * 10 ** n) for k, n in DEC.items()}     # half a unit of the last printed digit
T05, T01, T15 = Fr(1, 2), Fr(1, 10), Fr(3, 2)


def rule(d, n):
    """the seed rule on exact %p gaps: better = mean >= +0.5 and >= NEED[n] gaps > 0; worse = mean <= -0.5 and >= NEED[n] gaps < 0;
    a zero gap counts for neither direction"""
    m = sum(d, Fr(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= T05 and pos >= NEED[n]) else 'worse' if (m <= -T05 and neg >= NEED[n]) else 'no clear difference'
    return m, pos, neg, v


def _cmp(d, ea, eb):
    m, pos, neg, v = rule(d, len(d))
    ex = (sum(ea, Fr(0)) / len(ea)) / (sum(eb, Fr(0)) / len(eb))
    return dict(m=m, ex=ex, pos=pos, neg=neg, verdict=v, bar='pass' if (m >= T01 and ex <= T15) else 'below',
                bar_rev='pass' if (-m >= T01 and 1 / ex <= T15) else 'below')


def cmp(A, B, seeds, key, where):
    """A - B on `key` (%p): the seed rule, bar A and bar B (reverse), and the exact 4-corner rounding check (Codex BB P1-2)"""
    if len(seeds) not in NEED:
        stop(f'{where}: no rule for {len(seeds)} seeds')
    for s in seeds:
        if s not in A or s not in B:
            stop(f'{where}: seed {s} missing')
    fa = [exact(A[s][key], key, f'{where} A seed {s}') for s in seeds]
    fb = [exact(B[s][key], key, f'{where} B seed {s}') for s in seeds]
    ea = [exact(A[s]['syn_energy_uJ'], 'syn_energy_uJ', f'{where} A seed {s}') for s in seeds]
    eb = [exact(B[s]['syn_energy_uJ'], 'syn_energy_uJ', f'{where} B seed {s}') for s in seeds]
    d = [100 * (x - y) for x, y in zip(fa, fb)]
    bd = 100 * 2 * HALF[key]                                   # the largest move of one gap within the rounding (%p)
    he = HALF['syn_energy_uJ']
    r = _cmp(d, ea, eb)
    alt = [_cmp([x + sf * bd for x in d], [x + se * he for x in ea], [x - se * he for x in eb])
           for sf, se in itertools.product((1, -1), (1, -1))]
    bad = [l for l in ('verdict', 'bar', 'bar_rev') if any(a_[l] != r[l] for a_ in alt)]
    out = dict(d=[float(x) for x in d], mean_d=float(r['m']), mean_exact=str(r['m']), pos=r['pos'], neg=r['neg'], verdict=r['verdict'],
               energy_x=float(r['ex']), energy_exact=str(r['ex']), bar=r['bar'], bar_rev=r['bar_rev'], key=key, n=len(seeds),
               bound=float(bd), rounding='stable' if not bad else 'rounding boundary: ' + ', '.join(bad) + ' differ at a corner (withheld)')
    out['status'] = r['verdict'] if not bad else 'withheld'
    if bad:
        FLAGS.append(f'{where}: {", ".join(bad)}')
    return out


def observed(c):
    """the reading from the printed values, before the rounding check"""
    return ('shown' if c['verdict'] == 'better' else 'reversed' if c['verdict'] == 'worse' else 'bar only' if c['bar'] == 'pass'
            else 'reverse bar only' if c['bar_rev'] == 'pass' else 'not shown')


def reading(c):
    """shown (better), reversed (worse), bar only (no clear difference, bar A passed), reverse bar only (no clear difference, bar B
    passed), not shown; 'withheld' when the rounding check fails (no reading drawn)"""
    return observed(c) if c['rounding'] == 'stable' else 'withheld'


def _label(c, shown, reversed_, none, tail=''):
    v = reading(c)
    if v == 'withheld':
        return 'withheld (rounding boundary): no registered label is drawn' + tail
    lab = shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else '')
    return lab + tail


PNOTE = 'Qs / QKs have 147,456 more parameters (q_linear 384 x 384) than F'
SETTING = 'MIT-BIH, 11 tokens, relative position bias off'


def readout_label(c1):
    """C1 = F - Qs: graded direct query (BN only, no projection, no query neuron) vs spike-projected query (Linear -> BN -> LIF on the
    soma spikes); the value read out, the projection and the query neuron change together (not a pre-reset-specific claim)"""
    return _label(c1,
                  f'{SETTING}: the graded direct membrane query (BN only) is clearly better than the spike-projected query (Linear -> BN -> '
                  'LIF on the soma spikes)',
                  f'{SETTING}: the spike-projected query is clearly better than the graded direct membrane query -> no accuracy claim for '
                  'the graded direct readout; the spike-projected query becomes a modification candidate (reverse bar B '
                  f"{c1['bar_rev']}), to be confirmed separately",
                  f'{SETTING}: no clear difference between the graded direct membrane query and the spike-projected query -> the graded '
                  'direct query stays a design feature, not an accuracy advantage (not an equivalence)',
                  f"; the value read out, the projection and the query neuron change together; {PNOTE}; no claim that graded membranes "
                  f"are necessary or that spikes are better in general [F - Qs {c1['mean_d']:+.2f} %p, energy x{c1['energy_x']:.3f}]")


def routing_label(c2):
    """C2 = Qs - QKs: the spike-projected-query model that keeps the Hippocampus keys vs the one whose keys are replaced by keys from
    the Neocortex spikes (Codex BB P2-2: the replacement is stated; the effects it bundles are not separated)"""
    base = (f'{SETTING}, spike-projected queries: the model that keeps the Hippocampus keys (Qs) was compared with the model whose keys '
            'are replaced by keys from the Neocortex spikes (QKs)')
    return _label(c2,
                  base + ' -> keeping the Hippocampus keys is clearly better in this configuration',
                  base + ' -> replacing the keys by Neocortex-spike keys is clearly better in this configuration (reverse bar B '
                  f"{c2['bar_rev']}; a modification candidate, to be confirmed separately)",
                  base + ' -> no clear difference (not an equivalence)',
                  '; not separated: adding memory to the keys vs removing the Hippocampus content from them, the key input changing from '
                  'per-step spikes to one copy repeated over the T_h steps, the key-BN input distribution and the gradient path into the '
                  'Neocortex; no claim for graded queries, for spikes in general or for a key source in general '
                  f"[Qs - QKs {c2['mean_d']:+.2f} %p, energy x{c2['energy_x']:.3f}]")


def topology_label(c3):
    """C3 = F - QKs: our graded Q-only routing vs the SpikeWeave-inspired spike Q/K routing (several factors change together);
    C3 = C1 + C2 seed by seed, so it is not a third independent piece of evidence"""
    return _label(c3,
                  f'{SETTING}: the graded direct Q-only routing is clearly better than the SpikeWeave-inspired spike Q/K routing',
                  f'{SETTING}: the SpikeWeave-inspired spike Q/K routing is clearly better than the graded direct Q-only routing -> no '
                  'claim that our routing is the better design',
                  f'{SETTING}: no clear difference between the graded direct Q-only routing and the SpikeWeave-inspired spike Q/K routing',
                  f"; readout, projection, query neuron and key source differ together; {PNOTE}; C3 = C1 + C2 seed by seed (not "
                  f"independent evidence); not a SpikeWeave reproduction [F - QKs {c3['mean_d']:+.2f} %p, energy x{c3['energy_x']:.3f}]")


# ---------------------------------------------------------------- build
def build(cls, sha, check_code=True, check_art=True):
    del FLAGS[:]
    if check_code:
        code_same(sha)
    g = gates(cls, sha)
    Sx = {k: load_stored(cls, k) for k in STORED}
    Nw = {su: load_new(cls, su, sha) for su in NEW}
    W = {}
    if check_art:
        W.update(gate_artifacts(cls))
        for su in NEW:
            for k, (x, seeds) in NEW[su].items():
                for s in seeds:
                    d = Nw[su][k][s]
                    W[d['dir']] = artifacts(d, x, s, f'{su} {k} seed {s}', os.path.join(cls, '..', 'log', su))
    M = dict(F=Sx['F0'], Qs=Nw[ST]['Qs'], QKs=Nw[ST]['QKs'], B=Sx['B0'], QsOld=Sx['QsOld'])
    o = dict(sha=sha, gates=g, rows=sum(len(seeds) for su in NEW for _, seeds in NEW[su].values()), weights_sha256=W)
    C1 = cmp(M['F'], M['Qs'], S5, 'f1', 'C1 F-Qs')
    C2 = cmp(M['Qs'], M['QKs'], S5, 'f1', 'C2 Qs-QKs')
    C3 = cmp(M['F'], M['QKs'], S5, 'f1', 'C3 F-QKs')
    R = dict(F_B=cmp(M['F'], M['B'], S3, 'f1', 'R3 F-B'), B_Qs=cmp(M['B'], M['Qs'], S3, 'f1', 'R3 B-Qs'),
             F_Qs3=cmp(M['F'], M['Qs'], S3, 'f1', 'R3 F-Qs (seeds 42 / 7 / 2026)'))
    o.update(C1=C1, C2=C2, C3=C3, REF3=R, readings=dict(C1=reading(C1), C2=reading(C2), C3=reading(C3)),
             readout_label=readout_label(C1), routing_label=routing_label(C2), topology_label=topology_label(C3),
             qs_repro=repro_note(M['Qs'], M['QsOld']))
    o['cells'] = {k: {s: dict(f1=float(d['f1']), syn_energy_uJ=float(d['syn_energy_uJ']), rho_neo=float(d['rho_neo']),
                              rho_hippo=float(d['rho_hippo']), time_s=int(d['time_s']), params=int(d['params']), dir=d['dir'])
                      for s, d in rows.items()} for k, rows in M.items()}
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def ds(c):
    return ' / '.join(f'{x:+.4f}' for x in c['d'])


def crow(name, c):
    """withheld comparisons show 'withheld' in the verdict / bar / reading columns (Codex BB P1-2); the printed gaps stay visible"""
    w = c['rounding'] != 'stable'
    v, ba, bb = ('withheld',) * 3 if w else (c['verdict'], c['bar'], c['bar_rev'])
    return (f"| {name} | {ds(c)} | {c['mean_d']:+.4f} | {c['pos']} / {c['neg']} / {c['n']} | {v} | {c['energy_x']:.4f}x | {ba} | {bb} | "
            f"{reading(c)} |")


HEAD = ['| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |',
        '|---|---|---|---|---|---|---|---|---|']


MN = dict(F='graded direct query (pop LIF (나))', Qs='spike-projected query, Hippocampus K', QKs='spike-projected query + Neocortex K',
          B='spike readout through BN only (N50, stored)', QsOld='spike-projected query (stored r1, 546d16ba5)')


def markdown(o):
    L = [f"# qa29 (MIT-BIH): X1, spike-projected query (Qs) and Q+K routing (QKs) from the Neocortex, 5 seeds (sha {o['sha']})", '',
         f"Gate PASS: {len(o['gates'])} row, seed 42, = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['cond'] for g in o['gates'])}). {o['rows']} new rows read; {len(o['weights_sha256'])} run folders checked "
         '(gate + new runs: config.pt, weight file, best_log_0.csv epochs 0..29, final+result.csv against the row).', '',
         'd = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ of A / of B; 11 tokens, no relative '
         'position bias, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (zero gaps count '
         'for neither); bar A: mean >= +0.1 %p and energy <= 1.5x; bar B (reverse): mean <= -0.1 %p and energy B / A <= 1.5x; exact '
         '4-corner rounding check. Not a SpikeWeave reproduction.', ''] + HEAD + [
         crow('C1 graded direct - spike-projected query (F - Qs)', o['C1']),
         crow('C2 Q-only - Q+K routing (Qs - QKs)', o['C2']),
         crow('C3 graded Q-only - SW-inspired spike Q/K (F - QKs)', o['C3']), '',
         'Report only (3 seeds 42 / 7 / 2026; rule |mean| >= 0.5 %p and >= 2 of 3; B trained at 6ea4f79c1):', ''] + HEAD + [
         crow('F - B (graded vs spike, both BN only; = N50)', o['REF3']['F_B']),
         crow('B - Qs (BN only vs projection + query neuron on the spikes)', o['REF3']['B_Qs']),
         crow('F - Qs on seeds 42 / 7 / 2026', o['REF3']['F_Qs3']), '',
         f"readout label (C1): {o['readout_label']}", '', f"routing label (C2): {o['routing_label']}", '',
         f"topology label (C3): {o['topology_label']}", '', f"Qs reproduction note (report only): {o['qs_repro']['text']}", '',
         'rho_neo / rho_hippo = the neuron-weighted mean firing of all Neocortex / Hippocampus-path neurons (q_lif, k_lif included in '
         'rho_hippo), not the last soma spike rate; energy = syops synaptic estimate without the attention matmuls.', '',
         '## cells', '', '| model | macro-F1 % per seed | energy uJ (mean) | rho_neo (mean) | rho_hippo (mean) | params |',
         '|---|---|---|---|---|---|']
    for k in ('F', 'Qs', 'QKs', 'B', 'QsOld'):
        r = o['cells'][k]
        ss = [s for s in S5 if s in r]
        f = ' / '.join(f'{100 * r[s]["f1"]:.2f}' for s in ss)
        L.append(f"| {k} {MN[k]} | {f} | {st.mean(r[s]['syn_energy_uJ'] for s in ss):.3f} | {st.mean(r[s]['rho_neo'] for s in ss):.4f} | "
                 f"{st.mean(r[s]['rho_hippo'] for s in ss):.4f} | {' / '.join(str(p) for p in sorted({r[s]['params'] for s in ss}))} |")
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit as the short sha the runs record (the driver passes '
                    '$(git rev-parse --short HEAD)); default: the pre-registration tag')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows load, the code at --sha is registered')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the reproduction gate')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help=f'skip the git comparison with {BASE_SHA} (tests)')
    a = ap.parse_args()
    sha = a.sha or tag_sha()
    if a.precheck or a.gate_only:
        for k in STORED:
            load_stored(a.cls, k)
        manifest()                                   # the config manifest of the new runs is present and well-formed
        if not a.no_code_check:
            code_same(sha)
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored conditions load (registered seeds, sha and content), config manifest '
                  f'{len(manifest()["base"])} base keys, '
                  + ('the code comparison was skipped (--no-code-check)' if a.no_code_check
                     else f'code at {sha} = {BASE_SHA} apart from the registered change'))
            return
        g = gates(a.cls, sha)
        W = {} if a.no_artifacts else gate_artifacts(a.cls)          # Codex BB P1-1: the gate run's own files too
        print(f'GATE PASS: {len(g)} row = its stored row (' + ', '.join(f"{x['cond']} f1 {x['f1']}" for x in g) + f'), sha {sha}; '
              + ('run files not checked (--no-artifacts)' if a.no_artifacts else
                 f'{len(W)} run folder: config.pt (manifest + neo_readout memd), weights, best_log_0.csv 0..29, final+result.csv = row'))
        return
    o = build(a.cls, sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
