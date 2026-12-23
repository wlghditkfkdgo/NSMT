"""MODI 2026-12-23 (qa31 / E33; to be pre-registered in docs/MODI_PROJECT_LOG.md). MIT-BIH judge of the qa31 pool
(scripts/qa31_driver.sh): the dendrite proposal stage 1 -- the query readout of the pop LIF memd query model, the soma kept at the three
Neocortex sites (user request 12-23: "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5 seed, 30 run)를 사전 등록 / (가) + query에
spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함"). Self-contained: it reads RESULT
rows only (strictly), plus config.pt / the weight file / the CSV files of the new runs. Helpers follow summarize_qa29.py (same rules,
same checks); the SHD judge is summarize_qa31_shd.py, the joint stage-2 direction label summarize_qa31.py.

Stored protocol (VAL=0; key f1 = last-epoch test macro-F1; 11 tokens = patch 32 / stride 16; no relative position bias; seeds 42 / 7 /
2026 / 123 / 1024; the 5-seed rule of this log: better / worse = |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign, else no clear
difference; adoption bar = mean >= +0.1 %p and syops energy <= 1.5x, reported separately). Models:
  F    pop LIF (나) = graded direct query q = q_bn(m), m = the last Neocortex layer's reset-before soma membrane; stored
  Q0   q = q_bn(W0 m), W0 = Linear(D, D) (rd_pop_lif_memd_q0, --neo_qform soma_proj); new
  Q1   q = q_bn(W1 r), r = the last layer's 4 branch states (tau 4 / 8 / 16 / 32, non-resetting, holding token t), flattened
       branch-major [4D], W1 = Linear(4D, D) (rd_pop_lif_memd_q1, --neo_qform branch_proj); new
  Q2   q = LIF_q(q_bn(W1 r)) over the T_h steps (spikes) (rd_pop_lif_memd_q2, --neo_qform branch_proj_lif); new
  Qs   spike-projected query q = q_lif(q_bn(q_linear(soma spikes))) (qa29, f3b081f37); stored, report only
  L    late additive fusion (qa16, f96bcf639): q = q_bn(u0), the state added at the output projection neuron; stored, report only
Registered comparisons: G1 Q1 - Q0 (the 4 branch states vs the soma membrane, each through a learned projection + BN, graded; main;
a retrained comparison of two readout configurations: input information, projection capacity and the use of the last soma change together),
G2 Q1 - Q2 (graded vs spike query on the same branch readout; positive = graded better), G3 Q1 - F (the stage-1 readout vs the
reference), G4 Q0 - F (a learned projection added to the soma readout). G3 = G1 + G4 seed by seed (not independent evidence).
Report only (Codex BN P2-5: per-seed gaps, mean, sign counts, energy ratio; no verdict / bar / reading): Q2 - F, Q1 - L, Q2 - Qs.
The Q2 query activity is not checked on MIT-BIH (no per-module firing record; Codex BN P2-7).
Registered metric: d_s = 100 (f1_A,s - f1_B,s) %p, f1 = the RESULT f1 = last-epoch test macro-F1 (6 decimals); E = mean_s(syn_energy_uJ_A)
/ mean_s(syn_energy_uJ_B) (2 decimals; syops synaptic energy, attention matmuls not counted). Ties (d_s = 0) count for neither direction.
Bars, separate indicators: bar A = mean d >= +0.1 %p and E <= 1.5; bar B (reverse) = mean d <= -0.1 %p and 1 / E <= 1.5.
Readings: shown (better), reversed (worse), bar only (no clear difference, bar A passed), reverse bar only (no clear difference,
bar B passed), not shown; 'shown' is a 5-seed accuracy verdict, a bar is an adoption indicator only (no accuracy claim from it).
Registered labels: branch_label (G1), spike_label (G2), reference_label (G3 with G4 beside it).
Reproduction gate (stage 1): F seed 42, string-identical to its stored row in every field but time_s / sha / dir.
Report only (artifacts, Q1 / Q2): the Frobenius norm share of each branch block of W1 (columns k D .. (k + 1) D - 1) in the final weights
(best+model.pt = the last epoch, the tested weights) -- a weight-size description, not a utility measure (BN scale, branch
correlations and activation sizes act together).
Fail-closed: every raw.txt line is a RESULT line of unique key=value tokens; every new row matches exactly one registered condition
(cond / lr / val / pe / epochs, no token options), carries exactly the registered field set, the fixed values, metrics inside their
ranges, whole-number params / time_s, the registered seeds once each, its run folder = the registered name inside its suite, the
registered parameter count, one training sha = the registering commit; config.pt of every new run holds exactly the manifest keys with
the registered values and types (qa31_config_manifest.json + the switch) and run-specific keys that agree with the row and its folder;
the weight file best+model.pt = the registered state-dict signature of the condition (KEYSIG: keys / shapes / dtypes; the query-LIF
buffers for Q2 alone; finite values; the query projection's squared sum finite > 0; sha256 kept, Codex BN P2-1); log/best_log_0.csv holds epochs 0..29 and its last row agrees with the RESULT test values,
log/final+result.csv holds one row that agrees with every RESULT metric / energy / n_test / params value (the gate run too, its
config.pt = the manifest with neo_qform 'none'). The stored rows pass the same row checks and equal the content hash fixed at
registration (STORED_HASH). The code at the registering commit differs from BASE_SHA only in TRAIN_CHANGED, whose files must have
exactly the reviewed contents TRAIN_BLOBS (git blob ids), and NONTRAIN (the qa31 judges, tests, drivers, checkers, manifests); an
executable file below results/ or qa_2026* is outside the registered change (Codex BN P2-4). The decision records registered = code
checked and artifacts checked (Codex BN P1-1); the joint judge re-runs this build. Rounding:
the printed f1 (6 decimals) and syn_energy_uJ (2 decimals) are exact decimals; each true value lies within half a unit of its last digit;
the 4 corners (all d moved together by the F1 bound, the two energies moved apart by theirs) are evaluated in exact rational arithmetic;
a comparison whose verdict, bar A or bar B differs at any corner is 'withheld' (status, reading and label; no registered label is drawn).
usage (classification folder): python summarize_qa31_mitbih.py [--cls C --out O --sha S] [--precheck [--data DATA] | --gate-only]
  [--no-artifacts]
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
Q0C, Q1C, Q2C = 'rd_pop_lif_memd_q0', 'rd_pop_lif_memd_q1', 'rd_pop_lif_memd_q2'
QS, LFC = 'rd_pop_lif_spk', 'rd_pop_lif_memd_lf'
QF = {POP: 'none', Q0C: 'soma_proj', Q1C: 'branch_proj', Q2C: 'branch_proj_lif'}   # --neo_qform of each judged condition
BASE_SHA = '8a95ef8fe'
TAG = 'exp/nsmt-flif-neo-20261224-qa31-prereg'
GM, ST = 'flif-v1-mitbih-qa31-repro', 'flif-v1-mitbih-qa31t'
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
DEC = {'f1': 6, 'syn_energy_uJ': 2}                       # printed decimals of the two judged values (Codex BB P1-2; exact, no widening)
OUTN = 'flif-v1-qa31-mitbih'
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'neurons.py', 'layers.py', 'model.py', 'config.py', 'load_model.py', 'train_shd_qa30.py', 'scripts/run_mitbih4.sh',
    'scripts/run_shd_qa30.sh')}
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'summarize_qa31_mitbih.py', 'test_summarize_qa31_mitbih.py', 'summarize_qa31_shd.py', 'test_summarize_qa31_shd.py', 'summarize_qa31.py',
    'test_summarize_qa31.py', 'check_qa31_build.py', 'make_qa31_manifest.py', 'qa31_config_manifest.json', 'qa31_shd_config_manifest.json',
    'scripts/qa31_driver.sh', 'scripts/check_qa31_cmd.sh')}
# Codex BN P2-4: registration documents outside the code (not compared by code_same; allowed by check_qa31_cmd.sh k0a)
REG_DOCS = {'docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md'}
# Codex BN P2-1: sha256 of the sorted "key:shape:dtype" lines of best+model.pt per condition (the 1-epoch smoke runs at the registering
# code; the stored F seed 42 checkpoint has the F signature)
KEYSIG = {'rd_pop_lif_memd': '7507cb5d5febaa53bec169db8dd753151b7929cca7160de45209bd99e5a8153b',
          'rd_pop_lif_memd_q0': '611b85ed459a03e474300760d6edc7f03f7004907390b544527137861257d8e5',
          'rd_pop_lif_memd_q1': '7141e2201adf5e5ed6b32465473fe510892056bbde9de87ea92502c5fe8445a0',
          'rd_pop_lif_memd_q2': 'f6155a5e1393e0a8beb99e2b557c437d11cadf2370df30d03be4bb3e79d63f03'}
QLIF_KEYS = ['data_block.0.ssa.q_lif.neuron.b', 'data_block.0.ssa.q_lif.neuron.tau']
QLIN = {'rd_pop_lif_memd_q0': (384, 384), 'rd_pop_lif_memd_q1': (384, 1536), 'rd_pop_lif_memd_q2': (384, 1536)}
# git blob ids of the TRAIN_CHANGED files as reviewed: the registered diff = BASE_SHA -> these contents (written by `git hash-object`
# on the qa31 worktree before the registration commit)
TRAIN_BLOBS = {
    'NSMT/nsmt_flif_v1/classification/neurons.py': '1e608f7cf525caf0db152906116b93f69c4af449',
    'NSMT/nsmt_flif_v1/classification/layers.py': '4208af5c81ac8c3f6127f8bb56ca9a92e1cf0aae',
    'NSMT/nsmt_flif_v1/classification/model.py': '377d580f314b947d001881e0471ced9498fa97d5',
    'NSMT/nsmt_flif_v1/classification/config.py': 'd699b9325c4a8267a169ac1894ded6d292b786a2',
    'NSMT/nsmt_flif_v1/classification/load_model.py': 'ffb88d9c0105d435fdd1b5042b16ac2c4e91ee89',
    'NSMT/nsmt_flif_v1/classification/train_shd_qa30.py': 'fb0d5584e1c84926456ab33a47aa1dd885c11838',
    'NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh': '7e911cf4273fe9ef97641c07959e8fb87e88e244',
    'NSMT/nsmt_flif_v1/classification/scripts/run_shd_qa30.sh': '596711be9f94d86b8d773828e87de52fda4ebc00',
}
MANIFEST = os.path.join(HERE, 'qa31_config_manifest.json')
# parameter count of every condition (F stored rows; Q0 = F + W0 384 x 384 = 147,456; Q1 = Q2 = F + W1 1536 x 384 = 589,824 (Q2's
# query LIF has no parameter); Qs = F + q_linear 147,456; L = F + lf_bn 2 x 384)
PARAMS = {POP: 1083264, Q0C: 1230720, Q1C: 1673088, Q2C: 1673088, QS: 1230720, LFC: 1084032}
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
    Qs0=[('flif-v1-mitbih-qa29t', sp(QS), 'f3b081f37', S5)],
    L0=[('flif-v1-mitbih-qa16t', sp(LFC), 'f96bcf639', S5)],
)
STORED_SEEDS = dict(F0=S5, Qs0=S5, L0=S5)
# new rows: suite -> key -> (condition, seeds)
NEW = {ST: {'Q0': (sp(Q0C), S5), 'Q1': (sp(Q1C), S5), 'Q2': (sp(Q2C), S5)}}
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
FORBID = ('_nqf', '_nkey', '_asm', '_wu', '_kd', '_pt', '_teps', '_ntrep', '_lpad', '_ts', '_ni', '_nfh', '_tshuf', '_abn', '_axl', '_hp', '_fh', '_nomem',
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
    """the exact run folder name the code writes (config.py _iso) for a condition of this judge: every judged condition reads the
    memd readout (_nromemd) but Qs (spike readout, none); Q0 / Q1 / Q2 carry _nqf0 / _nqf1 / _nqf2 and L _nlf (after _ng1, before
    _nresms)"""
    c = x['cond']
    nro = '' if c == QS else '_nromemd'
    tag = {Q0C: '_nqf0', Q1C: '_nqf1', Q2C: '_nqf2', LFC: '_nlf'}.get(c, '')
    return (f"seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1{tag}_nresms_nalif_psi0.5{nro}_wdx")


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
            and q[-2].startswith(q[-3] + '+') and q[-4] == 'MITBIH' and q[-5] == suite
            and not any(m in b for m in FORBID if m not in '_' + base_name(x, s) + '_'))


def under(p, root):
    """p is a real folder below root: no link on the way, the resolved path inside the resolved root"""
    rp, rr = os.path.realpath(p), os.path.realpath(root)
    return os.path.isdir(p) and rp == os.path.abspath(p) and os.path.commonpath([rp, rr]) == rr and rp != rr


def row_hash(rows, seeds):
    h = hashlib.sha256()
    for s in seeds:
        h.update((' '.join(f'{k}={v}' for k, v in rows[s].items()) + '\n').encode())
    return h.hexdigest()


# sha256 of the stored rows the judge reuses (the RESULT tokens as written, seeds in the listed order); F0 = the qa16 / qa29 registered
# hashes; Qs0 / L0 computed at registration from the committed rows
STORED_HASH = {
    ('F0', 'flif-v1-mitbih-rd'): '16f6e8701c8229cd1b5523ba469641882148304428cb3fd30e58082de0187269',
    ('F0', 'flif-v1-mitbih-qa15t'): '338937e9c6eb89f165c8f1b72994aaf06237b486858ad2ffba2b3dc28ecb50db',
    ('Qs0', 'flif-v1-mitbih-qa29t'): '07365ad3645cda826f263eef3739e83d6bd07ebe0889a0742904459ed2d89065',
    ('L0', 'flif-v1-mitbih-qa16t'): 'e7a7242f02ecd73e54022b396e4748515541a3ad1cd607d923af9a9edf28f756',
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
             neo_neuron='pop_lif', neo_readout='memd', neo_res='ms', alpha=0.0, pop_taus='4,8,16,32', neo_memoryless=False,
             neo_query_u0=0, neo_late_fuse=0, neo_qpos=0, neo_mtq='none', neo_grad=1.0, pop_soma_init=0.5, aux_past='none')


# config.pt keys in which a judged run differs from the manifest base (= the Q1 config) beyond the delta (seed, neo_qform): none (the F
# gate run differs only in neo_qform 'none'; check_qa31_cmd.sh k3: a Q line and its F twin differ only in neo_qform)
MANIFEST_EXC = {POP: {}, Q0C: {}, Q1C: {}, Q2C: {}}


def expect_cfg(x, s):
    e = dict(PROTO)
    e.update(seed=int(s), neo_qform=QF[x['cond']], neo_key_neo=0, neo_mcal=0, neo_linrec=0, **MANIFEST_EXC[x['cond']])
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
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'neo_qform'} \
                or set(m['runspec']) != {'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params'} \
                or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


def delta_of(x, s):
    return dict(seed=int(s), neo_qform=QF[x['cond']])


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
    check_weights(torch.load(wp, map_location='cpu'), x['cond'], where)
    h = hashlib.sha256()
    with open(wp, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sd_sig(sd):
    return hashlib.sha256('\n'.join(f'{k}:{tuple(v.shape)}:{v.dtype}' for k, v in sorted(sd.items())).encode()).hexdigest()


def check_weights(w, cond, where):
    """Codex BN P2-1: best+model.pt is the registered model of the condition (state-dict key / shape / dtype signature; Q2 alone has
    the query-LIF buffers), every floating tensor finite, the query projection's squared sum finite and > 0"""
    import torch
    sd = w.get('model', w) if isinstance(w, dict) and 'model' in w and not torch.is_tensor(w.get('model')) else w
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: best+model.pt is not a state dict of tensors')
    if sd_sig(sd) != KEYSIG[cond]:
        stop(f'{where}: best+model.pt keys / shapes / dtypes are not the registered {cond} model ({len(sd)} tensors)')
    q = sorted(k for k in sd if 'q_lif' in k)
    if q != (QLIF_KEYS if cond == 'rd_pop_lif_memd_q2' else []):
        stop(f'{where}: best+model.pt query-LIF tensors {q}')
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        stop(f'{where}: best+model.pt non-finite values in {bad[:4]}')
    if cond in QLIN:
        W = sd['data_block.0.ssa.q_linear.weight']
        t = float(W.double().pow(2).sum())
        if tuple(W.shape) != QLIN[cond] or not (math.isfinite(t) and t > 0):
            stop(f'{where}: q_linear {tuple(W.shape)}, squared sum {t} (want {QLIN[cond]}, finite > 0)')


EXEC = ('.py', '.sh', '.bash', '.so', '.pyc', '.ipynb')


def outside_change(files):
    """changed paths (below NSMT/nsmt_flif_v1, NSMT/scripts) that are neither text results, analysis records, nor registered files;
    Codex BN P2-4: an executable file below results/ or qa_2026* is outside the registered change too"""
    return [f for f in files if (('/results/' not in f and '/qa_2026' not in f) or f.endswith(EXEC))
            and f not in NONTRAIN and f not in TRAIN_CHANGED]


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


SETTING = 'MIT-BIH, 11 tokens, relative position bias off'
DPAR = {'G1': 589824 - 147456, 'Q1F': 589824, 'Q0F': 147456}


def branch_label(g1):
    """G1 = Q1 - Q0: the query read from the last layer's 4 branch states vs from its soma membrane, each through a learned projection
    + BN (graded); information (4 D vs D values per unit) and capacity (W1 vs W0) change together"""
    return _label(g1,
                  f'{SETTING}: in this retrained comparison of two readout configurations, the query read from the 4 branch states (Q1) '
                  'is clearly better than the query read from the soma membrane (Q0), each through a learned projection + BN',
                  f'{SETTING}: the soma-membrane query (Q0) is clearly better than the branch-state query (Q1)',
                  f'{SETTING}: no clear difference between the branch-state query (Q1) and the soma-membrane query (Q0) (not an equivalence)',
                  f"; Q1 reads 4 D values per unit through W1 (+{DPAR['G1']:,} parameters vs W0): input information, projection capacity "
                  f"and the use of the last soma's integration / reset path change together (the last soma is not on Q1's task-loss "
                  f"path); not a test of stage 2 [Q1 - Q0 {g1['mean_d']:+.2f} %p, energy x{g1['energy_x']:.3f}]")


def spike_label(g2):
    """G2 = Q1 - Q2: the graded branch-state query vs the same query through a query LIF (spikes over the T_h steps); positive =
    graded better. MIT-BIH has no per-module firing record: the Q2 query activity is not checked here (rho_hippo includes it)"""
    return _label(g2,
                  f'{SETTING}: the graded branch-state query (Q1) is clearly better than the same query passed through a query LIF (Q2)',
                  f'{SETTING}: in stage 1 (soma kept), adding the query LIF (Q2) gave a clearly higher macro-F1 than the graded query (Q1)',
                  f'{SETTING}: no clear difference between the graded (Q1) and the spike (Q2) branch-state query (not an equivalence)',
                  f"; same parameters (the query LIF has none); Q2 query activity not checked on MIT-BIH (no per-module firing record; "
                  f"Codex BN P2-7) [Q1 - Q2 {g2['mean_d']:+.2f} %p, energy x{g2['energy_x']:.3f}]")


def reference_label(g3, g4):
    """G3 = Q1 - F with G4 = Q0 - F beside it; G3 = G1 + G4 seed by seed (not independent evidence)"""
    return _label(g3,
                  f'{SETTING}: the stage-1 branch-state query model (Q1) is clearly better than the reference F (q = BN(soma membrane))',
                  f'{SETTING}: the reference F is clearly better than the branch-state query model (Q1)',
                  f'{SETTING}: no clear difference between the branch-state query model (Q1) and the reference F',
                  f"; Q0 - F (a learned projection on the soma membrane): {reading(g4)} [{g4['mean_d']:+.2f} %p]; G3 = G1 + G4 seed by "
                  f"seed (not independent evidence); Q1 has +{DPAR['Q1F']:,} parameters vs F [Q1 - F {g3['mean_d']:+.2f} %p, energy "
                  f"x{g3['energy_x']:.3f}]")


def branch_shares(rows):
    """report only: |W1[:, k D:(k + 1) D]|_F^2 / |W1|_F^2 in the tested weights (best+model.pt = the last epoch) of each block's
    q_linear, per seed; a weight-size description, not a utility measure"""
    import torch
    out = {}
    for s, d in rows.items():
        w = torch.load(os.path.join(d['dir'], 'model_state', 'best+model.pt'), map_location='cpu')
        w = w.get('model', w) if isinstance(w, dict) else w
        sd = w if isinstance(w, dict) else w.state_dict()
        ks = [k for k in sd if k.endswith('ssa.q_linear.weight')]
        if len(ks) != 1 or tuple(sd[ks[0]].shape) != (384, 1536):
            stop(f'seed {s}: q_linear weights {[(k, tuple(sd[k].shape)) for k in ks]} (want one 384 x 1536)')
        W = sd[ks[0]].double()
        t = float(W.pow(2).sum())
        out[s] = [float(W[:, j * 384:(j + 1) * 384].pow(2).sum()) / t for j in range(4)]
    return out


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
    M = dict(F=Sx['F0'], Q0=Nw[ST]['Q0'], Q1=Nw[ST]['Q1'], Q2=Nw[ST]['Q2'], Qs=Sx['Qs0'], L=Sx['L0'])
    o = dict(sha=sha, task='MIT-BIH', gates=g, rows=sum(len(seeds) for su in NEW for _, seeds in NEW[su].values()), weights_sha256=W)
    C = dict(G1=cmp(M['Q1'], M['Q0'], S5, 'f1', 'G1 Q1-Q0'), G2=cmp(M['Q1'], M['Q2'], S5, 'f1', 'G2 Q1-Q2'),
             G3=cmp(M['Q1'], M['F'], S5, 'f1', 'G3 Q1-F'), G4=cmp(M['Q0'], M['F'], S5, 'f1', 'G4 Q0-F'))
    nf = len(FLAGS)
    R = {k: report_only(cmp(a_, b_, S5, 'f1', f'R {k}')) for k, a_, b_ in
         (('Q2 - F', M['Q2'], M['F']), ('Q1 - L', M['Q1'], M['L']), ('Q2 - Qs', M['Q2'], M['Qs']))}
    del FLAGS[nf:]                                   # report-only rows carry no rounding check (Codex BN P2-5)
    o['registration'] = dict(registered=bool(check_code and check_art), code_checked=bool(check_code), artifacts_checked=bool(check_art),
                             gate_rows=len(g), rows=o['rows'], artifacts=len(W), tag=TAG)
    o.update(comparisons=C, report_only=R, readings={k: reading(c) for k, c in C.items()}, verdicts={k: c['status'] for k, c in C.items()},
             labels=dict(branch_label=branch_label(C['G1']), spike_label=spike_label(C['G2']),
                         reference_label=reference_label(C['G3'], C['G4'])),
             g3_is_g1_plus_g4=all(Fr(x) == Fr(y) + Fr(z) for x, y, z in zip(
                 [str(Fr(100) * (Fr(M['Q1'][s]['f1']) - Fr(M['F'][s]['f1']))) for s in S5],
                 [str(Fr(100) * (Fr(M['Q1'][s]['f1']) - Fr(M['Q0'][s]['f1']))) for s in S5],
                 [str(Fr(100) * (Fr(M['Q0'][s]['f1']) - Fr(M['F'][s]['f1']))) for s in S5])))
    if check_art:
        o['branch_share'] = {k: branch_shares(M[k]) for k in ('Q1', 'Q2')}
    o['cells'] = {k: {s: dict(f1=float(d['f1']), syn_energy_uJ=float(d['syn_energy_uJ']), rho_neo=float(d['rho_neo']),
                              rho_hippo=float(d['rho_hippo']), time_s=int(d['time_s']), params=int(d['params']), dir=d['dir'])
                      for s, d in rows.items()} for k, rows in M.items()}
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def ds(c):
    return ' / '.join(f'{x:+.4f}' for x in c['d'])


def report_only(c):
    """Codex BN P2-5: a report-only comparison keeps the per-seed gaps, the mean, the sign counts and the energy ratio (no verdict,
    bar, reading or rounding check); the rounding flags of report-only rows are dropped"""
    return {k: c[k] for k in ('d', 'mean_d', 'mean_exact', 'pos', 'neg', 'n', 'energy_x', 'energy_exact', 'key')}


def rrow(name, c):
    return f"| {name} | {ds(c)} | {c['mean_d']:+.4f} | {c['pos']} / {c['neg']} / {c['n']} | {c['energy_x']:.4f}x |"


def crow(name, c):
    """withheld comparisons show 'withheld' in the verdict / bar / reading columns; the printed gaps stay visible"""
    w = c['rounding'] != 'stable'
    v, ba, bb = ('withheld',) * 3 if w else (c['verdict'], c['bar'], c['bar_rev'])
    return (f"| {name} | {ds(c)} | {c['mean_d']:+.4f} | {c['pos']} / {c['neg']} / {c['n']} | {v} | {c['energy_x']:.4f}x | {ba} | {bb} | "
            f"{reading(c)} |")


HEAD = ['| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | verdict | energy A / B | bar A | bar B | reading |',
        '|---|---|---|---|---|---|---|---|---|']
MN = dict(F='q = BN(soma membrane) (pop LIF (나), stored)', Q0='q = BN(W0 soma membrane)', Q1='q = BN(W1 [4 branch states])',
          Q2='q = LIF_q(BN(W1 [4 branch states]))', Qs='spike-projected query (qa29, stored)', L='late additive fusion (qa16, stored)')


def markdown(o):
    C, R = o['comparisons'], o['report_only']
    L = [f"# qa31 (MIT-BIH): dendrite proposal stage 1, query readouts Q0 / Q1 / Q2, 5 seeds (sha {o['sha']})", '',
         f"Gate PASS: {len(o['gates'])} row, seed 42, = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['cond'] for g in o['gates'])}). {o['rows']} new rows read; {len(o['weights_sha256'])} run folders checked "
         '(gate + new runs: config.pt, weight file, best_log_0.csv epochs 0..29, final+result.csv against the row).', '',
         'd = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ of A / of B; 11 tokens, no relative '
         'position bias, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (zero gaps count '
         'for neither); bar A: mean >= +0.1 %p and energy <= 1.5x; bar B (reverse): mean <= -0.1 %p and energy B / A <= 1.5x; exact '
         '4-corner rounding check.', ''] + HEAD + [
         crow('G1 branch states - soma membrane, both projected (Q1 - Q0)', C['G1']),
         crow('G2 graded - spike query, branch states (Q1 - Q2)', C['G2']),
         crow('G3 stage-1 readout - reference (Q1 - F)', C['G3']),
         crow('G4 projected soma - reference (Q0 - F)', C['G4']), '',
         f"G3 = G1 + G4 seed by seed (exact): {o['g3_is_g1_plus_g4']}", '',
         'Report only (5 seeds; per-seed gaps, mean, sign counts and the energy ratio only, no verdict, Codex BN P2-5):', '',
         '| comparison A - B | per seed (%p) | mean (%p) | d > 0 / d < 0 / n | energy A / B |', '|---|---|---|---|---|',
         rrow('Q2 - F', R['Q2 - F']), rrow('Q1 - L (late additive fusion, qa16)', R['Q1 - L']),
         rrow('Q2 - Qs (spike query: branch states vs soma spikes)', R['Q2 - Qs']), '',
         f"branch label (G1): {o['labels']['branch_label']}", '', f"spike label (G2): {o['labels']['spike_label']}", '',
         f"reference label (G3 / G4): {o['labels']['reference_label']}", '',
         'rho_neo / rho_hippo = the neuron-weighted mean firing of all Neocortex / Hippocampus-path neurons (q_lif included in rho_hippo), '
         'not the last soma spike rate; energy = syops synaptic estimate without the attention matmuls (the query Linear reads '
         'real-valued membranes: MAC).', '',
         '## cells', '', '| model | macro-F1 % per seed | energy uJ (mean) | rho_neo (mean) | rho_hippo (mean) | params |',
         '|---|---|---|---|---|---|']
    for k in ('F', 'Q0', 'Q1', 'Q2', 'Qs', 'L'):
        r = o['cells'][k]
        ss = [s for s in S5 if s in r]
        f = ' / '.join(f'{100 * r[s]["f1"]:.2f}' for s in ss)
        L.append(f"| {k} {MN[k]} | {f} | {st.mean(r[s]['syn_energy_uJ'] for s in ss):.3f} | {st.mean(r[s]['rho_neo'] for s in ss):.4f} | "
                 f"{st.mean(r[s]['rho_hippo'] for s in ss):.4f} | {' / '.join(str(p) for p in sorted({r[s]['params'] for s in ss}))} |")
    if 'branch_share' in o:
        L += ['', 'W1 branch-block weight shares (tau 4 / 8 / 16 / 32; report only, a weight-size description):']
        for k in ('Q1', 'Q2'):
            for s in S5:
                L.append(f"- {k} seed {s}: " + ' / '.join(f'{x:.3f}' for x in o['branch_share'][k][s]))
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default=os.path.join(HERE, 'results'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit as the short sha the runs record (the driver passes '
                    '$(git rev-parse --short HEAD)); default: the pre-registration tag')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows load, the code at --sha is registered')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the reproduction gate')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help=f'skip the git comparison with {BASE_SHA} (tests)')
    ap.add_argument('--data', default=None, help='precheck (Codex BN P2-3): the DATA folder the runs will use = the manifest root_path')
    a = ap.parse_args()
    sha = a.sha or tag_sha()
    if a.precheck or a.gate_only:
        for k in STORED:
            load_stored(a.cls, k)
        manifest()                                   # the config manifest of the new runs is present and well-formed
        if not a.no_code_check:
            code_same(sha)
        if a.data is not None and a.data != manifest()['base'].get('root_path'):
            stop(f'DATA {a.data} is not the manifest root_path {manifest()["base"].get("root_path")} (config.pt would differ)')
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored conditions load (registered seeds, sha and content), config manifest '
                  f'{len(manifest()["base"])} base keys, '
                  + ('the code comparison was skipped (--no-code-check)' if a.no_code_check
                     else f'code at {sha} = {BASE_SHA} apart from the registered change')
                  + ('' if a.data is None else '; DATA = the manifest root_path'))
            return
        g = gates(a.cls, sha)
        W = {} if a.no_artifacts else gate_artifacts(a.cls)          # Codex BB P1-1: the gate run's own files too
        print(f'GATE PASS: {len(g)} row = its stored row (' + ', '.join(f"{x['cond']} f1 {x['f1']}" for x in g) + f'), sha {sha}; '
              + ('run files not checked (--no-artifacts)' if a.no_artifacts else
                 f'{len(W)} run folder: config.pt (manifest, neo_qform none), weights, best_log_0.csv 0..29, final+result.csv = row'))
        return
    o = build(a.cls, sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1, allow_nan=False)
    print(md)


if __name__ == '__main__':
    main()
