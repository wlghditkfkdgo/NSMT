"""MODI 2026-12-15 (user request 12-15 20:1x item 1 (가); pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-15). MIT-BIH judge of the
qa16 pool (scripts/qa16_driver.sh): where the Neocortex state meets the attention (direct membrane query vs late additive fusion) and a
position-only control. Self-contained: it reads RESULT rows only (strictly), plus config.pt / the weight file of the new runs.

Stored protocol (VAL=0; key f1 = last-epoch test macro-F1; 11 tokens = patch 32 / stride 16; seeds 42 / 7 / 2026 / 123 / 1024; the
5-seed rule of this log: better / worse = |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign, else no clear difference; adoption bar =
mean >= +0.1 %p and syops energy <= 1.5x, reported separately). Suffix 0 = no relative position bias, 1 = the bias on. Models:
  F  pop LIF (나) = direct membrane query (q = q_bn(last Neocortex layer's reset-before soma membrane)), stored
  M  the same with the memoryless Neocortex (every token alone), stored          U  Neocortex removed (q = q_bn(u0)), stored
  D  Spikformer(DE), stored (reference)
  L  late additive fusion, new: q = q_bn(u0) (the current token, as U); the Neocortex state (F's query source) is added after attention
     at the output projection neuron: BN(W_proj a) + lf_bn(state)
  LM late additive fusion with the memoryless state, new
  P  position-only control, new: M plus a learned absolute position vector per token (zeros at the start) added to the Neocortex
     membrane before q_bn (current token + its position, no history)
Comparisons (per bias setting): G1 F - L (main: direct vs late coupling, both carry the state); G2 F - M and L - LM (gap to this
memoryless manipulation, per coupling; the memoryless control also silences the Neocortex spikes, so not a state-carrying-only effect)
and G3 their interaction; G4 L - U, LM - U, F - U (the state added late / at the query vs no state); G5 M - LM (query interface vs late
current path, both memoryless); P1 F - P (state-carrying model vs memoryless + learned position; an observation, not a content claim);
P2 P - M (the position table added to the memoryless query); bias effect X1 - X0 of L / LM / P; interactions
gap(bias on) - gap(bias off) of G1 and P1; references F - D, L - D, P - D (report only).
Readings: shown (better), reversed (worse), bar only (no clear difference, adoption bar passed), not shown. Registered labels: coupling
label from G1 (both settings), memory-claim note from G2, position label from P1 (see coupling_label / position_label).
Reproduction gates (stage 1): 4 rows, seed 42 (F0, M0, U0, F1), each string-identical to its stored row in every field but time_s /
sha / dir.
Fail-closed: every raw.txt line is a RESULT line of unique key=value tokens; every new row matches exactly one registered condition
(cond / lr / val / pe / epochs, no token options), carries exactly the registered field set, the fixed values, metrics inside their
ranges, rho_neo = None exactly for U and D, whole-number params / time_s, the registered seeds once each, its run folder inside its
suite with the registered tag and exactly the registered markers (new runs and gates: exactly the registered folder name, base_name),
the registered parameter count (new runs), one training sha per suite = the registering commit; config.pt of every new run holds exactly
the manifest keys with the registered values and types (qa16_config_manifest.json + the switches) and run-specific keys that agree with
the row and its folder; the weight file exists (sha256 kept). The stored rows pass the same checks and equal the
content hash fixed at registration (STORED_HASH). The code at the registering commit differs from 6de61f99b (the qa15 pool) only in
TRAIN_CHANGED (the model change, checked by check_qa16_build.py and the gates) and NONTRAIN (judges, tests, drivers, checkers).
Verdicts / bars / labels that flip when the printed values move by half their last digit (F1 and energy moved independently) are
withheld.
usage (forecasting folder): python summarize_qa16.py [--cls C --out O --sha S] [--precheck | --gate-only] [--no-artifacts]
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
N2 = ('123', '1024')
S5 = S3 + N2
NEED = {5: 4}
POP = 'rd_pop_lif_memd'
NML, NQU, SF = POP + '_nml', POP + '_nqu', 'spkall_lif'
LF, LFN, NPOS = POP + '_lf', POP + '_lfnml', POP + '_npos'
BASE_SHA = '6de61f99b'
TAG = 'exp/nsmt-flif-neo-20261215-qa16-prereg'
GM, GMB, ST, STB = 'flif-v1-mitbih-qa16-repro', 'flif-v1-mitbih-qa16-repro1', 'flif-v1-mitbih-qa16t', 'flif-v1-mitbih-qa16tb'
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
OUTWARD = 1 + 1e-6          # the half unit widened outward (as summarize_qa13_judge, Codex M1 P1)
OUTN = 'flif-v1-qa16'
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'layers.py', 'model.py', 'config.py', 'load_model.py', 'forecast_wrap.py', 'scripts/run_mitbih4.sh')}
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('check_qa16_build.py',)} | {
    f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
        'summarize_qa16.py', 'test_summarize_qa16.py', 'scripts/qa16_driver.sh', 'scripts/check_qa16_cmd.sh', 'qa16_config_manifest.json')}
# full config.pt of a new run (Codex U P1-2): base + delta (the registered switches) + runspec (paths / date / parameter count, checked
# against the row and its folder). base = config.pt of the smoke run, written by the real runner and parser; see the file's note
MANIFEST = os.path.join(HERE, 'qa16_config_manifest.json')
# parameter count of every new condition (smoke rows; F0 / M0 1,083,264 + lf_bn 768 or + position table 4,224; + 168 with the bias)
PARAMS = {('rd_pop_lif_memd_lf', '0'): 1084032, ('rd_pop_lif_memd_lf', '1'): 1084200, ('rd_pop_lif_memd_lfnml', '0'): 1084032,
          ('rd_pop_lif_memd_lfnml', '1'): 1084200, ('rd_pop_lif_memd_npos', '0'): 1087488, ('rd_pop_lif_memd_npos', '1'): 1087656}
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
    M0=[('flif-v1-mitbih-ctl', sp(NML), 'c75bce3a9', S3), ('flif-v1-mitbih-qa15t', sp(NML), '6de61f99b', N2)],
    U0=[('flif-v1-mitbih-nqu', sp(NQU), '486de068d', S3), ('flif-v1-mitbih-qa15t', sp(NQU), '6de61f99b', N2)],
    D0=[('flif-v1-mitbih-r1', sp(SF), '546d16ba5', S3), ('flif-v1-mitbih-qa15t', sp(SF), '6de61f99b', N2)],
    F1=[('flif-v1-mitbih-pe1', sp(POP, '1'), '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', sp(POP, '1'), '6de61f99b', N2)],
    M1=[('flif-v1-mitbih-pe1', sp(NML, '1'), '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', sp(NML, '1'), '6de61f99b', N2)],
    U1=[('flif-v1-mitbih-pe1', sp(NQU, '1'), '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', sp(NQU, '1'), '6de61f99b', N2)],
    D1=[('flif-v1-mitbih-pe1sf', sp(SF, '1'), '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', sp(SF, '1'), '6de61f99b', N2)],
)
# new rows: suite -> key -> (condition, seeds)
NEW = {
    ST: {f'{m}0': (sp(c), S5) for m, c in (('L', LF), ('LM', LFN), ('P', NPOS))},
    STB: {f'{m}1': (sp(c, '1'), S5) for m, c in (('L', LF), ('LM', LFN), ('P', NPOS))},
}
# reproduction gates: (condition of the gate row, stored key, suite); seed 42. The bias-on gate has its own suite: the runner's tag and
# stdout name do not carry PE, so the two F gates must not share a log folder
GATES = ((sp(POP), 'F0', GM), (sp(NML), 'M0', GM), (sp(NQU), 'U0', GM), (sp(POP, '1'), 'F1', GMB))
NUMF = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'syn_energy_uJ', 'firing_rate', 'rho_hippo', 'n_test', 'params', 'time_s')
BASEKEYS = ('exp cond dataset seed lr val overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 acc1 acc2 acc3 acc4 '
            'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_test syn_energy_uJ '
            'firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir').split()
UNIT = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'rho_hippo')                       # fractions in [0, 1]
POSF = ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syn_energy_uJ')
FIXED = dict(exp='nsmt_flif_v1_cls', alpha='0.5', lr_final='0', n_test='32833', dataset='MITBIH', wdx='1')
FORBID = ('_asm', '_wu', '_kd', '_pt', '_teps', '_ntrep', '_lpad', '_ts', '_ni', '_nfh', '_tshuf', '_abn', '_axl', '_hp', '_fh')
MEMLESS = (NML, LFN, NPOS)
# sha256 of the stored rows the judge reuses (the RESULT tokens as written, seeds in the listed order), fixed at registration
STORED_HASH = {
    ('F0', 'flif-v1-mitbih-rd'): '16f6e8701c8229cd1b5523ba469641882148304428cb3fd30e58082de0187269',
    ('M0', 'flif-v1-mitbih-ctl'): 'f0eeb4e1ba1e97aca8be7e684f86f63ec97a71e97db074fb48da6a1a52f317ae',
    ('U0', 'flif-v1-mitbih-nqu'): '3ba0ac849841b52b7c1c1f979548ea6e9b5deb50dcdd661280fe8341458cd20f',
    ('D0', 'flif-v1-mitbih-r1'): 'b697b39a1bf5fb2f419a061c50008aec7307f0f4c49b6df5a643c8e11a3c53f8',
    ('F1', 'flif-v1-mitbih-pe1'): '335288f201bbf6bb360162fb42de696adb08fcf29315a9010d4e6f6cd00b1656',
    ('M1', 'flif-v1-mitbih-pe1'): '1a44b607825a685943b556b3d648ead6660abbb20aab43ade1d338a722e91616',
    ('U1', 'flif-v1-mitbih-pe1'): 'a5678dd89fa8aa67d456cb191643b21ec5ae0f5c419bd40a5a5959966e805bb5',
    ('D1', 'flif-v1-mitbih-pe1sf'): 'abb5b0598ee4b87dcf417c1ebd4d8df198b0cb00c614c84d732f789282c0e4b0',
    ('F0', 'flif-v1-mitbih-qa15t'): '338937e9c6eb89f165c8f1b72994aaf06237b486858ad2ffba2b3dc28ecb50db',
    ('M0', 'flif-v1-mitbih-qa15t'): '156c76e959fe732451b5865daf0386769bbe0c1f0ca0d210b4416af259c42df9',
    ('U0', 'flif-v1-mitbih-qa15t'): '1b6f2c1fa52dfb3d07a93cd9f240b58858139f797c82aaa35cc25c91ac354fd7',
    ('D0', 'flif-v1-mitbih-qa15t'): 'e6bda3d3c0abd4cbff8350ec3db3f1069560fa565941640d16737ffe78d71bca',
    ('F1', 'flif-v1-mitbih-qa15tb'): 'a07584e8c740f8dc9a779fa6e0e19946cde3940bd11e9614dbb75b5bee51c154',
    ('M1', 'flif-v1-mitbih-qa15tb'): '208993caa8e1f6c1828e4494d25eaa25fe6d0ba390d79188f75fec977b9c5e1b',
    ('U1', 'flif-v1-mitbih-qa15tb'): '31a336136177ee25612b98d2267a33521b6edddea8caf4c376b14da1f9a78e76',
    ('D1', 'flif-v1-mitbih-qa15tb'): 'd4d78389b1c75114ae510ba6a0363b62a3a6a0e628a70a918a7a40f136801ff0',
}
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
    fix = dict(FIXED, aux='0.1' if x['cond'] == SF else '0')
    for k, v in fix.items():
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
    if x['cond'] in (NQU, SF):
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: no Neocortex neurons run)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')


def tag_of(x):
    return f"{x['cond']}_lr0.01_v{x['val']}_wdx"


def need_of(x):
    n = ['_nope_'] if x['pe'] == '0' else []
    if x['cond'] in MEMLESS:
        n.append('_nomem_')
    n += {NQU: ['_nqu_'], LF: ['_nlf_'], LFN: ['_nlf_'], NPOS: ['_nqpos_']}.get(x['cond'], [])
    return n


def markers_ok(base, x):
    """the run folder name carries exactly the markers of the condition: each switch marker once or not at all, and no marker of an
    option this pool never sets"""
    b = '_' + base + '_'
    c = x['cond']
    sw = {'_nope_': x['pe'] == '0', '_nomem_': c in MEMLESS, '_nqu_': c == NQU, '_nlf_': c in (LF, LFN), '_nqpos_': c == NPOS,
          '_nshuf_': False, '_mbval_': False, '_tp_': False}
    if any(len(re.findall(f'(?={re.escape(m)})', b)) != int(w) for m, w in sw.items()):
        return False
    return not any(m in b for m in FORBID)


def folder_ok(d, x, suite, s):
    p = d.get('dir', '')
    return (p == os.path.normpath(p) and '/../' not in p and f'/{suite}/MITBIH/' in p and f'+{tag_of(x)}+seed{s}+' in p
            and os.path.basename(p).startswith(f'seed{s}_') and markers_ok(os.path.basename(p), x))


def base_name(x, s):
    """the exact run folder name the registering code writes (config.py _iso) for a pop LIF (나) condition of this pool (new runs and
    gates; Codex U P1-2: no other model or training option may appear, e.g. _ng0, _rstzero, _psi1, _tau99)"""
    c = x['cond']
    sw = (['_nomem'] if c in MEMLESS else []) + {NQU: ['_nqu'], LF: ['_nlf'], LFN: ['_nlf'], NPOS: ['_nqpos']}.get(c, [])
    return (f"seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4{'_nope' if x['pe'] == '0' else ''}_xaquery_ng1" + ''.join(sw)
            + '_nresms_nalif_psi0.5_nromemd_wdx')


def run_dir_re(x, s):
    return (r'\d{6}\+' + re.escape(f'{tag_of(x)}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384'
                                   '+num_heads+8+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn'))


def folder_exact(d, x, suite, s):
    """.../<suite>/MITBIH/<date>/<date>+<tag>+seed<s>+...+epoch+30+lr+0.01+gating+attn/<base_name>, nothing else"""
    p = d.get('dir', '')
    q = p.split('/')
    return (x['cond'] != SF and folder_ok(d, x, suite, s) and len(q) >= 6 and q[-1] == base_name(x, s)
            and re.fullmatch(run_dir_re(x, s), q[-2]) is not None and re.fullmatch(r'\d{6}', q[-3]) is not None
            and q[-2].startswith(q[-3] + '+') and q[-4] == 'MITBIH' and q[-5] == suite)


def under(p, root):
    """p is a real folder below root: no link on the way, the resolved path inside the resolved root"""
    rp, rr = os.path.realpath(p), os.path.realpath(root)
    return os.path.isdir(p) and rp == os.path.abspath(p) and os.path.commonpath([rp, rr]) == rr and rp != rr


def row_hash(rows, seeds):
    h = hashlib.sha256()
    for s in seeds:
        h.update((' '.join(f'{k}={v}' for k, v in rows[s].items()) + '\n').encode())
    return h.hexdigest()


def load_part(cls, key, suite, x, sha, seeds):
    out = {}
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        if not match(d, x):
            continue
        s = d.get('seed')
        where = f'{suite} {x["cond"]} pe {x["pe"]} seed {s} (stored {key})'
        if s not in seeds:
            stop(f'{where}: unexpected seed (want {list(seeds)})')
        if s in out:
            stop(f'{where}: duplicate seed')
        check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want {sha})')
        if not folder_ok(d, x, suite, s):
            stop(f'{where}: run folder name outside the suite / without its tag {tag_of(x)} / markers {need_of(x)}: {d.get("dir")}')
        out[s] = d
    if set(out) != set(seeds):
        stop(f'{suite} {x["cond"]} pe {x["pe"]} (stored {key}): seeds {sorted(out)} (want {list(seeds)})')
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
    if set(out) != set(S5):
        stop(f'stored {key}: seeds {sorted(out)} (want {list(S5)})')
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
        if d['params'] != str(PARAMS[(x['cond'], x['pe'])]):
            stop(f'{where}: params={d["params"]} (registered {PARAMS[(x["cond"], x["pe"])]})')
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
             neo_shuffle=False, neo_trep=0, neuron_all='lif')


def expect_cfg(x, s):
    c = x['cond']
    e = dict(PROTO)
    e.update(seed=int(s), ssa_pe=int(x['pe']), neo_memoryless=(c in MEMLESS), neo_query_u0=(1 if c == NQU else 0),
             neo_late_fuse=(1 if c in (LF, LFN) else 0), neo_qpos=(1 if c == NPOS else 0))
    if c == SF:
        e.update(hippo_ssa=True, alpha=0.1)
    else:
        e.update(hippo_ssa=False, hippo_xattn=True, hippo_xattn_mode='query', neo_neuron='pop_lif', neo_readout='memd', neo_res='ms',
                 alpha=0.0, pop_taus='4,8,16,32')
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
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'ssa_pe', 'neo_late_fuse', 'neo_memoryless', 'neo_qpos'} \
                or set(m['runspec']) != {'save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params'} \
                or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


def delta_of(x, s):
    c = x['cond']
    return dict(seed=int(s), ssa_pe=int(x['pe']), neo_late_fuse=int(c in (LF, LFN)), neo_memoryless=(c in MEMLESS), neo_qpos=int(c == NPOS))


def cfg_problems(cfg, d, x, s):
    """everything config.pt of a new run must hold: exactly the manifest keys, base + delta values (strict type), the hand-written
    registered subset (expect_cfg), and run-specific keys that agree with the row and its folder"""
    m = manifest()
    want = dict(m['base'])
    want.update(delta_of(x, s))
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
    if not (type(mp) is int and mp == PARAMS[(x['cond'], x['pe'])] and str(mp) == d['params']):
        bad['model_params'] = (mp, PARAMS[(x['cond'], x['pe'])], d['params'])
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    return bad


def artifacts(d, x, s, where, root):
    """the run folder is a real folder below its suite's log folder; config.pt of a new run holds the registered values; the weight
    file exists; returns its sha256"""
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
    h = hashlib.sha256()
    with open(wp, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def outside_change(files):
    """changed paths (below NSMT/nsmt_flif_v1, NSMT/scripts) that are neither text results, analysis records, nor registered files"""
    return [f for f in files if '/results/' not in f and '/qa_2026' not in f and f not in NONTRAIN and f not in TRAIN_CHANGED]


def code_same(sha):
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', '-C', top, 'diff', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    ch = outside_change(r.stdout.split())
    if ch:
        stop(f'code at {sha} differs from {BASE_SHA} outside the registered change: {ch[:6]}')
    return True


def tag_sha():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'pre-registration tag {TAG} not found (pass --sha)')
    return r.stdout.strip()


def gates(cls, sha):
    out = []
    for su in sorted({g[2] for g in GATES}):
        n = len(strict_raw(os.path.join(cls, su, 'raw.txt')))
        if n != sum(g[2] == su for g in GATES):
            stop(f'{su}: {n} rows, want {sum(g[2] == su for g in GATES)}')
    for x, key, su in GATES:
        rows = strict_raw(os.path.join(cls, su, 'raw.txt'))
        m = [d for d in rows if match(d, x)]
        if len(m) != 1 or m[0].get('seed') != '42':
            stop(f'{su}: {len(m)} rows for {x["cond"]} pe {x["pe"]} (want 1, seed 42)')
        g, r = m[0], load_stored(cls, key)['42']
        where = f'gate {x["cond"]} pe {x["pe"]}'
        check_row(g, x, where)
        if g.get('sha') != sha:
            stop(f'{where}: sha {g.get("sha")} (want the registering commit {sha})')
        if not folder_exact(g, x, su, '42'):
            stop(f'{where}: run folder is not the registered name (suite {su}, {base_name(x, "42")}): {g.get("dir")}')
        free = {'time_s', 'sha', 'dir'}
        if set(g) != set(r):
            stop(f'{where}: fields differ from the stored row: {sorted(set(g) ^ set(r))}')
        diff = sorted(k for k in g if k not in free and g[k] != r[k])
        if diff:
            stop(f'{where}: differs from the stored row in {diff[:8]} ({ {k: (g[k], r[k]) for k in diff[:4]} })')
        out.append(dict(cond=x['cond'], pe=x['pe'], stored=STORED[key][0][0], stored_sha=r['sha'], fields=len(g) - len(free), f1=g['f1']))
    return out


# ---------------------------------------------------------------- statistics
def half(sv):
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2) or '')) * OUTWARD


def rule(d, n):
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= NEED[n]) else 'worse' if (m <= -0.5 and neg >= NEED[n]) else 'no clear difference'
    return m, pos, neg, v


def _cmp(d, ea, eb):
    m, pos, neg, v = rule(d, len(d))
    ex = st.mean(ea) / st.mean(eb)
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar='pass' if (m >= 0.1 and ex <= 1.5) else 'below')


def cmp(A, B, seeds, key, where):
    """A - B on `key` (%p) with the 5-seed rule, the adoption bar, and the rounding check (F1 and energy moved independently by half
    their last printed digit: 4 corners)"""
    if len(seeds) not in NEED:
        stop(f'{where}: no rule for {len(seeds)} seeds')
    for s in seeds:
        if s not in A or s not in B:
            stop(f'{where}: seed {s} missing')
    d = [100 * (float(A[s][key]) - float(B[s][key])) for s in seeds]
    b = [100 * (half(A[s][key]) + half(B[s][key])) for s in seeds]
    ea = [float(A[s]['syn_energy_uJ']) for s in seeds]
    eb = [float(B[s]['syn_energy_uJ']) for s in seeds]
    ha = [half(A[s]['syn_energy_uJ']) for s in seeds]
    hb = [half(B[s]['syn_energy_uJ']) for s in seeds]
    r = _cmp(d, ea, eb)
    alt = [_cmp([x + sf * y for x, y in zip(d, b)], [x + se * y for x, y in zip(ea, ha)], [x - se * y for x, y in zip(eb, hb)])
           for sf, se in itertools.product((1, -1), (1, -1))]
    bad = [l for l in ('verdict', 'bar') if any(a[l] != r[l] for a in alt)]
    r.update(key=key, n=len(seeds), bound=b,
             rounding='stable' if not bad else 'rounding boundary: ' + ', '.join(bad) + ' flip within the output rounding (withheld)')
    if bad:
        FLAGS.append(f'{where}: {", ".join(bad)}')
    return r


def inter(a, b, pos, neg, where):
    """per-seed difference of two comparisons a - b (same seeds); +-0.5 %p and the 5-seed sign count"""
    if a['n'] != b['n']:
        stop(f'{where}: seed counts differ')
    x = [p - q for p, q in zip(a['d'], b['d'])]
    bd = [p + q for p, q in zip(a['bound'], b['bound'])]

    def lab(v):
        m, p, n, w = rule(v, len(v))
        return m, p, n, (pos if w == 'better' else neg if w == 'worse' else 'no clear interaction')
    m, p, n, v = lab(x)
    alt = [lab([u + sg * w for u, w in zip(x, bd)])[3] for sg in (1, -1)]
    r = dict(d=x, mean=m, positive=p, negative=n, verdict=v, n=len(x),
             rounding='stable' if all(u == v for u in alt) else 'rounding boundary: verdict flips within the output rounding (withheld)')
    if r['rounding'] != 'stable':
        FLAGS.append(f'{where}: verdict')
    return r


def reading(c):
    """a gap as a reading: shown (better), bar only (no clear difference, adoption bar passed), reversed (worse), not shown"""
    v = ('shown' if c['verdict'] == 'better' else 'reversed' if c['verdict'] == 'worse' else 'bar only' if c['bar'] == 'pass'
         else 'not shown')
    return v if c['rounding'] == 'stable' else f'withheld (rounding boundary): {v}'


BIAS = {'0': 'without the position bias', '1': 'with the position bias'}


def coupling_label(g1):
    """registered label from G1 = F - L (direct membrane query - late additive fusion, both carry the state), per bias setting"""
    r = {pe: reading(g1[pe]) for pe in '01'}
    wh = any(v.startswith('withheld') for v in r.values())
    v = {pe: r[pe].split(': ')[-1] for pe in '01'}
    if v['0'] == 'reversed' or v['1'] == 'reversed':
        at = ' and '.join(BIAS[pe] for pe in '01' if v[pe] == 'reversed')
        lab = (f'late additive fusion is clearly better than the direct membrane query ({at}) -> late fusion becomes a modification '
               'candidate, to be confirmed on a separate split or dataset; no claim that the direct interface is the better coupling')
    elif v['0'] == 'shown' and v['1'] == 'shown':
        lab = ('the direct membrane query is clearly better than late additive fusion with and without the position bias -> the coupling '
               'location is a supported design choice on this protocol (not a memory claim)')
    elif v['0'] == 'shown' or v['1'] == 'shown':
        at = BIAS['0' if v['0'] == 'shown' else '1']
        lab = (f'the direct membrane query is clearly better than late additive fusion only {at} -> a configuration-dependent coupling '
               'advantage; no general superiority claim')
    else:
        lab = ('no clear difference between the direct membrane query and late additive fusion (both settings) -> the direct interface '
               'stays a concrete design feature, not a superior coupling')
    return ('withheld (rounding boundary): ' if wh else '') + lab + (
        f" [F - L: without the bias {r['0']} {g1['0']['mean_d']:+.2f}, with the bias {r['1']} {g1['1']['mean_d']:+.2f} %p]")


def memory_note(g2):
    """Codex R rule 4: a direct-vs-late advantage is not a memory claim unless the direct memory gap (F - M) is shown. Each setting keeps
    its own status shown / withheld / not shown (Codex U P2-5: a withheld comparison is not merged into 'not shown'). The memoryless
    control also silences the Neocortex spikes, so even a shown F - M is not a state-carrying-only effect (log 0)"""
    r = {pe: reading(g2[pe]['direct']) for pe in '01'}
    stt = {pe: 'withheld' if r[pe].startswith('withheld') else 'shown' if r[pe] == 'shown' else 'not shown' for pe in '01'}
    shown = [BIAS[pe] for pe in '01' if stt[pe] == 'shown']
    wh = [BIAS[pe] for pe in '01' if stt[pe] == 'withheld']
    if shown:
        head = ('the gap to the memoryless control F - M is shown ' + ' and '.join(shown) + ' (an effect of this memoryless manipulation, '
                'which also silences the Neocortex spikes; not a state-carrying-only effect)')
        if wh:
            head += '; withheld (rounding boundary) ' + ' and '.join(wh)
    elif wh:
        head = ('the gap to the memoryless control F - M is withheld (rounding boundary) ' + ' and '.join(wh) + ' and not shown otherwise '
                '-> undetermined; no "memory improves accuracy" claim from this pool')
    else:
        head = 'the gap to the memoryless control F - M is not shown in either setting -> no "memory improves accuracy" claim from this pool'
    return head + (
        f" [F - M: without the bias {r['0']} {g2['0']['direct']['mean_d']:+.2f}, with the bias {r['1']} "
        f"{g2['1']['direct']['mean_d']:+.2f}; L - LM: {reading(g2['0']['late'])} {g2['0']['late']['mean_d']:+.2f} / "
        f"{reading(g2['1']['late'])} {g2['1']['late']['mean_d']:+.2f} %p]")


def position_label(p1, g2, p2):
    """registered label from P1 = F - P, per bias setting. An observation, not a content claim (Codex U P1-1): F - P changes state
    carrying, active Neocortex computation (the memoryless control barely spikes) and the position table together, so a shown F - P does
    not say that past content adds beyond position. F - M and P - M are printed beside it"""
    out = []
    for pe in '01':
        v = reading(p1[pe])
        w = v.split(': ')[-1]
        lab = ('the state-carrying model is clearly better than the memoryless + learned-position control' if w == 'shown' else
               'the memoryless + learned-position control is clearly better than the state-carrying model' if w == 'reversed' else
               'no clear difference between the state-carrying model and the memoryless + learned-position control (adoption bar passed '
               'only)' if w == 'bar only' else
               'no clear difference between the state-carrying model and the memoryless + learned-position control')
        out.append(('withheld (rounding boundary): ' if v.startswith('withheld') else '') + f"{BIAS[pe]}: {lab} [F - P "
                   f"{p1[pe]['mean_d']:+.2f}; F - M {reading(g2[pe]['direct'])} {g2[pe]['direct']['mean_d']:+.2f}; P - M {reading(p2[pe])} "
                   f"{p2[pe]['mean_d']:+.2f} %p]")
    return '; '.join(out) + ' (not a claim that past content adds beyond position: state carrying, Neocortex activity and the position table differ together)'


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
        for su in NEW:
            for k, (x, seeds) in NEW[su].items():
                for s in seeds:
                    d = Nw[su][k][s]
                    W[d['dir']] = artifacts(d, x, s, f'{su} {k} seed {s}', os.path.join(cls, '..', 'log', su))
    M = dict(Sx)
    M.update(Nw[ST])
    M.update(Nw[STB])
    for k, v in M.items():
        if set(v) != set(S5):
            stop(f'{k}: seeds {sorted(v)} (want {list(S5)})')
    o = dict(sha=sha, gates=g, rows=sum(len(seeds) for su in NEW for _, seeds in NEW[su].values()), weights_sha256=W)
    c5 = lambda X, Y, w: cmp(M[X], M[Y], S5, 'f1', w)      # noqa: E731
    G1, G2, G3, G4, G5, P1, P2, REF = {}, {}, {}, {}, {}, {}, {}, {}
    for pe in '01':
        G1[pe] = c5(f'F{pe}', f'L{pe}', f'G1 pe{pe} F-L')
        G2[pe] = dict(direct=c5(f'F{pe}', f'M{pe}', f'G2 pe{pe} F-M'), late=c5(f'L{pe}', f'LM{pe}', f'G2 pe{pe} L-LM'))
        G3[pe] = inter(G2[pe]['direct'], G2[pe]['late'], 'memory gap larger with the direct query', 'memory gap larger with late fusion',
                       f'G3 pe{pe}')
        G4[pe] = dict(L_U=c5(f'L{pe}', f'U{pe}', f'G4 pe{pe} L-U'), LM_U=c5(f'LM{pe}', f'U{pe}', f'G4 pe{pe} LM-U'),
                      F_U=c5(f'F{pe}', f'U{pe}', f'G4 pe{pe} F-U'))
        G5[pe] = c5(f'M{pe}', f'LM{pe}', f'G5 pe{pe} M-LM')
        P1[pe] = c5(f'F{pe}', f'P{pe}', f'P1 pe{pe} F-P')
        P2[pe] = c5(f'P{pe}', f'M{pe}', f'P2 pe{pe} P-M')
        REF[pe] = dict(F_D=c5(f'F{pe}', f'D{pe}', f'R pe{pe} F-D'), L_D=c5(f'L{pe}', f'D{pe}', f'R pe{pe} L-D'),
                       P_D=c5(f'P{pe}', f'D{pe}', f'R pe{pe} P-D'))
    bias = {m: c5(f'{m}1', f'{m}0', f'bias {m}') for m in ('F', 'L', 'LM', 'P', 'M', 'U')}
    bint = dict(G1=inter(G1['1'], G1['0'], 'direct advantage larger with the bias', 'direct advantage smaller with the bias', 'bias x G1'),
                P1=inter(P1['1'], P1['0'], 'history advantage larger with the bias', 'history advantage smaller with the bias', 'bias x P1'))
    o.update(G1=G1, G2=G2, G3=G3, G4=G4, G5=G5, P1=P1, P2=P2, REF=REF, bias=bias, bias_inter=bint,
             readings={pe: dict(G1=reading(G1[pe]), F_M=reading(G2[pe]['direct']), L_LM=reading(G2[pe]['late']), L_U=reading(G4[pe]['L_U']),
                                LM_U=reading(G4[pe]['LM_U']), F_U=reading(G4[pe]['F_U']), M_LM=reading(G5[pe]), F_P=reading(P1[pe]),
                                P_M=reading(P2[pe])) for pe in '01'},
             coupling_label=coupling_label(G1), memory_note=memory_note(G2), position_label=position_label(P1, G2, P2))
    cl = {k: {s: dict(f1=float(d['f1']), syn_energy_uJ=float(d['syn_energy_uJ']), rho_neo=d.get('rho_neo'), time_s=int(float(d['time_s'])),
                      params=int(float(d['params'])), dir=d['dir']) for s, d in rows.items()} for k, rows in M.items()}
    o['cells'] = cl
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def ds(c):
    return ' / '.join(f'{x:+.2f}' for x in c['d'])


def rb(c):
    return '' if c['rounding'] == 'stable' else ' (rounding boundary)'


def crow(name, c):
    return f"| {name} | {ds(c)} | {c['mean_d']:+.2f} | {c['verdict']} | {c['energy_x']:.3f}x | {c['bar']} | {reading(c)} |{rb(c)}"


def irow(name, c):
    return f"| {name} | {ds(c)} | {c['mean']:+.2f} | {c['verdict']} |{rb(c)}"


MN = dict(F='direct query (pop LIF (나))', M='direct, memoryless', U='Neocortex removed (q = q_bn(u0))', D='Spikformer(DE)',
          L='late additive fusion', LM='late fusion, memoryless state', P='position-only (memoryless + learned position)')


def markdown(o):
    L = [f"# qa16 (MIT-BIH): direct membrane query vs late additive fusion, position-only control, 5 seeds (sha {o['sha']})", '',
         f"Gates PASS: {len(o['gates'])} rows, seed 42, each = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['cond'] + ' pe' + g['pe'] for g in o['gates'])}). {o['rows']} new rows read; "
         f"{len(o['weights_sha256'])} run folders checked (config.pt, weight file).", '',
         'Test macro-F1, 11 tokens, seeds 42 / 7 / 2026 / 123 / 1024; rule: |mean| >= 0.5 %p and >= 4 of 5 seeds; bar: mean >= +0.1 %p and '
         'energy <= 1.5x.', '',
         '| bias | comparison | per seed (%p) | mean | verdict | energy | bar | reading |', '|---|---|---|---|---|---|---|---|']
    rows = (('G1', lambda pe: o['G1'][pe], 'G1 direct - late fusion (F - L)'),
            ('G2', lambda pe: o['G2'][pe]['direct'], 'G2 direct memory gap (F - M)'),
            ('G2', lambda pe: o['G2'][pe]['late'], 'G2 late-fusion memory gap (L - LM)'),
            ('G4', lambda pe: o['G4'][pe]['L_U'], 'G4 late state vs no state (L - U)'),
            ('G4', lambda pe: o['G4'][pe]['LM_U'], 'G4 late memoryless state vs no state (LM - U)'),
            ('G4', lambda pe: o['G4'][pe]['F_U'], 'G4 direct vs no state (F - U)'),
            ('G5', lambda pe: o['G5'][pe], 'G5 direct memoryless - late memoryless (M - LM)'),
            ('P1', lambda pe: o['P1'][pe], 'P1 history - position-only (F - P)'),
            ('P2', lambda pe: o['P2'][pe], 'P2 position-only - memoryless (P - M)'),
            ('R', lambda pe: o['REF'][pe]['F_D'], 'ref direct - Spikformer(DE) (F - D)'),
            ('R', lambda pe: o['REF'][pe]['L_D'], 'ref late fusion - Spikformer(DE) (L - D)'),
            ('R', lambda pe: o['REF'][pe]['P_D'], 'ref position-only - Spikformer(DE) (P - D)'))
    for pe in '01':
        for _, f, nm in rows:
            L.append(crow(f"{'on' if pe == '1' else 'off'} | {nm}", f(pe)))
    L += ['', '| interaction | per seed (%p) | mean | verdict |', '|---|---|---|---|']
    for pe in '01':
        L.append(irow(f"G3 bias {'on' if pe == '1' else 'off'}: (F - M) - (L - LM)", o['G3'][pe]))
    L.append(irow('G1 gap(bias on) - gap(bias off)', o['bias_inter']['G1']))
    L.append(irow('P1 gap(bias on) - gap(bias off)', o['bias_inter']['P1']))
    L += ['', '| bias effect (on - off) | per seed (%p) | mean | verdict | energy | bar | reading |', '|---|---|---|---|---|---|---|']
    for m in ('F', 'L', 'LM', 'P', 'M', 'U'):
        L.append(crow(MN[m], o['bias'][m]))
    L += ['', f"coupling label: {o['coupling_label']}", '', f"memory note: {o['memory_note']}", '',
          f"position label: {o['position_label']}", '',
          '## cells', '', '| model | macro-F1 % per seed | energy uJ (mean) | Neocortex firing (mean) | params |', '|---|---|---|---|---|']
    for k in sorted(o['cells'], key=lambda z: (z[-1], z[:-1])):
        r = o['cells'][k]
        f = ' / '.join(f'{100 * r[s]["f1"]:.2f}' for s in S5)
        e = st.mean(r[s]['syn_energy_uJ'] for s in S5)
        rh = [float(r[s]['rho_neo']) for s in S5 if r[s]['rho_neo'] not in (None, 'None')]
        pa = sorted({r[s]['params'] for s in S5})
        L.append(f"| {k} {MN[k[:-1]]}, bias {'on' if k[-1] == '1' else 'off'} | {f} | {e:.2f} | {(f'{st.mean(rh):.4f}' if rh else '-')} | "
                 f"{' / '.join(str(p) for p in pa)} |")
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit (default: the pre-registration tag)')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows load, the code at --sha is registered')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the 4 reproduction gates')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help='skip the git comparison with 6de61f99b (tests)')
    a = ap.parse_args()
    sha = a.sha or tag_sha()
    if a.precheck or a.gate_only:
        for k in STORED:
            load_stored(a.cls, k)
        manifest()                                   # the config manifest of the new runs is present and well-formed
        if not a.no_code_check:
            code_same(sha)
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored conditions load (5 seeds each, registered sha and content), config manifest '
                  f'{len(manifest()["base"])} base keys, '
                  + ('the code comparison was skipped (--no-code-check)' if a.no_code_check
                     else f'code at {sha} = {BASE_SHA} apart from the registered change'))
            return
        g = gates(a.cls, sha)
        print(f'GATE PASS: {len(g)} rows = their stored rows (' + ', '.join(f"{x['cond']} pe{x['pe']} f1 {x['f1']}" for x in g) + f'), sha {sha}')
        return
    o = build(a.cls, sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
