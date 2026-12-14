"""MODI 2026-12-15 (user request 12-15 items 4 and 5; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-15). MIT-BIH judge of the qa15
pool (scripts/qa15_driver.sh). Self-contained: it reads RESULT rows only (strictly), plus config.pt / the weight file of the new runs.

Part A (validation stage, VAL=1; key val_f1 = last-epoch validation macro-F1; seeds 42 / 7 / 2026; the registered 3-seed rule: better /
worse = |mean| >= 0.5 %p and >= 2 of 3 seeds of that sign, else no clear difference; adoption bar = mean >= +0.1 %p and syops energy
<= 1.5x). Cells (pop LIF (나), no position bias unless stated):
  b11 = patch 32 / stride 16 (11 tokens, stored)        p8 = patch 8 / stride 4 (46 token end points, 8 samples each, stored)
  lp  = patch 32 / stride 4 / lpad 24 (the same 46 end points, 32 samples each, stored)
  c8 / c16 / c32 = the 24 end points 7, 15, ..., 191 with 8 / 16 / 32 samples per token (new; overlap 0 / 50 / 75 %)
  A1  every cell - b11                                   A2  samples per token at fixed end points: c32 - c8, c16 - c8, c32 - c16, lp - p8
  A3  end points at fixed samples per token: p8 - c8 (46 vs 24, 8 samples), lp - c32 (46 vs 24, 32 samples); b11 - c32 reported
  A4  interaction (lp - p8) - (c32 - c8)                 cause label from A2 c32 - c8 and A3 p8 - c8 (see cause())
  A5  Neocortex gaps at c8 and c32, bias off and on: model - memoryless, model - Neocortex removed, model - order-shuffled
  A6  bias effect per model (bias on - bias off)         A7  readings: gap with the bias on (shown / bar only / not shown / reversed),
      gap(c8) - gap(c32) with the bias on, gap(bias on) - gap(bias off) per cell
  A8  the model against Spikformer(DE) on the same tokens (c8, c32): both without the bias, both with the bias, and the model
      without the bias against Spikformer(DE) with it (added after Codex design discussion N: a same-tokenization baseline)
  A9  the cells with the bias on against the stored 11-token model (c8 / c32 with the bias - b11): the accuracy comparison of the
      direction label (Codex plan audit P: the candidate that shows the memory gain is the one whose accuracy is compared)
  direction label (registered decision rule for the next structural step; see direction()): from the c8 readings with the bias on
  the A2 / A3 label describes 'more samples per token at the same end points'; the embedding size, the input overlap and the left
  padding change with it, so it is not a single-cause identification
  the test-file scores of the same runs (trained on 80 % of the training file) are reported beside, never used for a label
Part B (stored protocol, VAL=0; key f1 = last-epoch test macro-F1; 11 tokens; seeds 42 / 7 / 2026 / 123 / 1024; the 5-seed rule
this log used before with these five seeds: |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign; the 3-seed rule on the original seeds is
printed beside):
  models F (pop LIF (나)), S (order-shuffled), M (memoryless), R (every token alone, repeated 4 times), U (Neocortex removed),
  D (Spikformer(DE)); suffix 0 = no position bias, 1 = relative position bias
  B1  gaps F - S / F - M / F - R / F - U / F - D without and with the bias       B3  bias effect X1 - X0
  B4  interaction gap(bias on) - gap(bias off)                                     B5  F0 - D1, M1 - F0 (reported)
  readings: each gap with the bias on (shown / bar only / not shown / reversed); 3-seed vs 5-seed verdict of every gap; the mean of
  the two new seeds alone is printed beside (report only, no rule for 2 seeds). Five seeds are five initialisations on the same test
  file, not a new test set.
Reproduction gates (stage 1): 7 rows, seed 42, each string-identical to its stored row in every field but time_s / sha / dir.
Fail-closed: every raw.txt line is a RESULT line of unique key=value tokens; every new row matches exactly one registered condition
(cond / lr / val / pe / epochs / patch / stride / lpad), carries exactly the registered field set (no other field), the fixed values
(exp, alpha, aux 0.1 for Spikformer(DE) and 0 otherwise, lr_final, n_test), metrics inside their ranges, rho_neo = None exactly for
the Neocortex-removed control and Spikformer(DE), whole-number params / time_s, has the registered seeds once each, its run folder
inside its suite (no '..', no link; real path below the suite's log folder when the artifacts are checked) with the registered tag and
exactly the registered markers (numbered markers by value and count), one training sha per suite = the registering commit; config.pt
of every new run holds the registered values; the weight file exists (sha256 kept). The stored rows the judge reuses pass the same
field / value / folder-name checks and equal the content hash fixed at registration (STORED_HASH). The training code at the registering commit equals
6ea4f79c1 (the qa13 pool) apart from NONTRAIN (judges, tests, evaluation files, drivers, and the runner's STRIDE rule, whose command
lines are compared by scripts/check_qa15_cmd.sh). Verdicts / bars / labels that flip when the printed values move by half their last
digit (F1 and energy moved independently) are withheld.
usage (forecasting folder): python summarize_qa15.py [--cls C --out O --sha S] [--precheck | --gate-only] [--no-artifacts]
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
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = ('42', '7', '2026')
N2 = ('123', '1024')
S5 = S3 + N2
NEED = {3: 2, 5: 4}
POP = 'rd_pop_lif_memd'
NML, NSH, NQU, NTR, SF = POP + '_nml', POP + '_nshuf', POP + '_nqu', POP + '_ntrep', 'spkall_lif'
BASE_SHA = '6ea4f79c1'
TAG = 'exp/nsmt-flif-neo-20261215-qa15-prereg'
GM, SV, SVB, ST, STB = ('flif-v1-mitbih-qa15-repro', 'flif-v1-mitbih-qa15v', 'flif-v1-mitbih-qa15vb', 'flif-v1-mitbih-qa15t',
                        'flif-v1-mitbih-qa15tb')
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
CELL = {None: {}, 'c8': dict(patch='8', stride='8'), 'c16': dict(patch='16', stride='8', lpad='8'),
        'c32': dict(patch='32', stride='8', lpad='24'), 'p8': dict(patch='8'), 'lp': dict(patch='32', stride='4', lpad='24')}
OUTWARD = 1 + 1e-6          # the half unit widened outward (as summarize_qa13_judge, Codex M1 P1)
OUTN = 'flif-v1-qa15'
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'causal_eval.py', 'fillpos_eval.py', 'qa13_diag.py', 'qa13eval_tables.py', 'qa13eval_validate.py', 'scripts/qa13diag_run.sh',
    'scripts/qa13eval_run.sh', 'test_qa13_diag_rows.py', 'test_qa13eval_validate.py', 'scripts/run_mitbih4.sh')} | {
    f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
        'summarize_qa13_tok0.py', 'test_summarize_qa13_tok0.py', 'scripts/qa13tok0_driver.sh', 'scripts/check_qa13tok0_cmd.sh',
        'summarize_qa13_judge.py', 'test_summarize_qa13_judge.py', 'summarize_qa15.py', 'test_summarize_qa15.py',
        'scripts/qa15_driver.sh', 'scripts/check_qa15_cmd.sh')}
FLAGS = []


class Stop(SystemExit):
    pass


def stop(msg):
    print(f'STOP: {msg}')
    raise Stop(1)


def sp(cond, pe='0', val='0', cell=None):
    return dict(cond=cond, pe=pe, val=val, cell=cell)


def V(cond, cell=None, pe='0'):
    return sp(cond, pe=pe, val='1', cell=cell)


# stored rows the judge reuses: key -> (suite, condition, training sha); seeds 42 / 7 / 2026 each
STORED = dict(
    F0=('flif-v1-mitbih-rd', sp(POP), 'ebcf18399'), M0=('flif-v1-mitbih-ctl', sp(NML), 'c75bce3a9'),
    S0=('flif-v1-mitbih-ctl', sp(NSH), 'c75bce3a9'), U0=('flif-v1-mitbih-nqu', sp(NQU), '486de068d'),
    R0=('flif-v1-mitbih-kdabl', sp(NTR), '6ea4f79c1'), D0=('flif-v1-mitbih-r1', sp(SF), '546d16ba5'),
    F1=('flif-v1-mitbih-pe1', sp(POP, pe='1'), '6ea4f79c1'), M1=('flif-v1-mitbih-pe1', sp(NML, pe='1'), '6ea4f79c1'),
    U1=('flif-v1-mitbih-pe1', sp(NQU, pe='1'), '6ea4f79c1'), D1=('flif-v1-mitbih-pe1sf', sp(SF, pe='1'), '6ea4f79c1'),
    b11=('flif-v1-mitbih-tok', V(POP), '6ea4f79c1'), n11=('flif-v1-mitbih-tok', V(NML), '6ea4f79c1'),
    u11=('flif-v1-mitbih-tok', V(NQU), '6ea4f79c1'), p8=('flif-v1-mitbih-tok', V(POP, 'p8'), '6ea4f79c1'),
    lp=('flif-v1-mitbih-tok', V(POP, 'lp'), '6ea4f79c1'), lpn=('flif-v1-mitbih-tok', V(NML, 'lp'), '6ea4f79c1'),
    lpu=('flif-v1-mitbih-tok', V(NQU, 'lp'), '6ea4f79c1'))
# new rows: suite -> key -> (condition, seeds)
NEW = {
    SV: {f'{c}{m}0': (V(cond, c), S3) for c in ('c8', 'c32') for m, cond in (('F', POP), ('M', NML), ('U', NQU), ('S', NSH), ('D', SF))}
    | {'c16F0': (V(POP, 'c16'), S3)},
    SVB: {f'{c}{m}1': (V(cond, c, '1'), S3) for c in ('c8', 'c32')
          for m, cond in (('F', POP), ('M', NML), ('U', NQU), ('S', NSH), ('D', SF))},
    ST: {f'{m}0': (sp(cond), N2) for m, cond in (('F', POP), ('M', NML), ('S', NSH), ('U', NQU), ('R', NTR), ('D', SF))},
    STB: {f'{m}1': (sp(cond, pe='1'), S5) for m, cond in (('S', NSH), ('R', NTR))}
    | {f'{m}1': (sp(cond, pe='1'), N2) for m, cond in (('F', POP), ('M', NML), ('U', NQU), ('D', SF))},
}
# reproduction gates: (condition of the gate row, stored key)
GATES = ((sp(POP), 'F0'), (sp(NML), 'M0'), (sp(NSH), 'S0'), (sp(NQU), 'U0'), (sp(NTR), 'R0'), (sp(SF), 'D0'), (V(POP), 'b11'))
NUMF = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'syn_energy_uJ', 'firing_rate', 'rho_hippo', 'n_test', 'params', 'time_s')
BASEKEYS = ('exp cond dataset seed lr val overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 acc1 acc2 acc3 acc4 '
            'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_test syn_energy_uJ '
            'firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir').split()
VALKEYS = ('val_f1', 'val_tot_acc')
UNIT = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'rho_hippo')                       # fractions in [0, 1]
POSF = ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syn_energy_uJ')
FIXED = dict(exp='nsmt_flif_v1_cls', alpha='0.5', lr_final='0', n_test='32833', dataset='MITBIH', wdx='1')
FORBID = ('_asm', '_wu', '_kd', '_pt', '_teps')            # markers of options this pool never sets
# sha256 of the stored rows the judge reuses (seeds 42 / 7 / 2026, the RESULT tokens as written), fixed at registration
STORED_HASH = {
    'F0': '16f6e8701c8229cd1b5523ba469641882148304428cb3fd30e58082de0187269',
    'M0': 'f0eeb4e1ba1e97aca8be7e684f86f63ec97a71e97db074fb48da6a1a52f317ae',
    'S0': 'c9763e231fb939849405db79b333c1807810953947e300646bc4cbbf60ed81c1',
    'U0': '3ba0ac849841b52b7c1c1f979548ea6e9b5deb50dcdd661280fe8341458cd20f',
    'R0': '4dad80e435a0083d80944c4cf1a829a52f0af96e07fafb4f753fb1ae6fe362bb',
    'D0': 'b697b39a1bf5fb2f419a061c50008aec7307f0f4c49b6df5a643c8e11a3c53f8',
    'F1': '335288f201bbf6bb360162fb42de696adb08fcf29315a9010d4e6f6cd00b1656',
    'M1': '1a44b607825a685943b556b3d648ead6660abbb20aab43ade1d338a722e91616',
    'U1': 'a5678dd89fa8aa67d456cb191643b21ec5ae0f5c419bd40a5a5959966e805bb5',
    'D1': 'abb5b0598ee4b87dcf417c1ebd4d8df198b0cb00c614c84d732f789282c0e4b0',
    'b11': '889c98062d74b52bc110348fc8f40087dc2e71477cdd48524e80288ae8d21029',
    'n11': '506f5283d431a455c0eaf21fdabda872d5aae8b25280d100d2919edd4b1ed682',
    'u11': 'e84211e6d0f2adae9f3e9e1a2519e844a9a7f7f5fcd500dc249cdae3e552ccd0',
    'p8': 'ceae551c6b2d3ea24ba270061cf2790c2d46e94b139deb7e687705f6276dc4fd',
    'lp': 'c485612e21cea70f74143f8fe821adbeeb96bb131ab8cfec1ee58d4b6b3a39ca',
    'lpn': '38cc4029b1503228a71d3ff3fbdb545e5ddaf0d1e9be83f916e20a5ddfe70c40',
    'lpu': 'b367e85bf6ce48cf2516ad08b59b2f8c3eee515a9a397e35305bb1107e18e4ff',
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
    c = CELL[x['cell']]
    return all(d.get(k) == c.get(k) for k in EXTRA)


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
    if x['val'] != '1' and 'val_f1' in d:
        stop(f'{where}: val_f1 on a val=0 row')
    want = set(BASEKEYS) | (set(VALKEYS) if x['val'] == '1' else set()) | set(CELL[x['cell']])
    if set(d) != want:
        stop(f'{where}: fields differ from the registered set: {sorted(set(d) ^ want)[:8]}')
    for k in NUMF:
        fnum(d, k, where)
    fix = dict(FIXED, aux='0.1' if x['cond'] == SF else '0')
    for k, v in fix.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (want {v})')
    for k in UNIT + (VALKEYS if x['val'] == '1' else ()):
        if not 0 <= fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    for k in ('f1',) + (('val_f1',) if x['val'] == '1' else ()):
        if not fnum(d, k, where) > 0:
            stop(f'{where}: {k}={d[k]} outside (0, 1]')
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
    c = CELL[x['cell']]
    return (f"{x['cond']}_lr0.01_v{x['val']}_wdx" + (f"_p{c['patch']}" if 'patch' in c else '') + (f"_s{c['stride']}" if 'stride' in c else '')
            + (f"_lp{c['lpad']}" if 'lpad' in c else ''))


def need_of(x):
    c = CELL[x['cell']]
    n = []
    if x['pe'] == '0':
        n.append('_nope_')
    n += {NML: ['_nomem_'], NSH: ['_nshuf_'], NQU: ['_nqu_'], NTR: ['_ntrep4_']}.get(x['cond'], [])
    if x['val'] == '1':
        n.append('_mbval_')
    if 'lpad' in c:
        n.append(f"_lpad{c['lpad']}_")
    if 'stride' in c:
        n += [f"_ts{c['stride']}_", '_tp_']
    return n


def markers_ok(base, x):
    """the run folder name carries exactly the markers of the condition: each switch marker once or not at all, each numbered
    marker (_ts<S>, _lpad<L>, _ntrep<K>) with the registered value and no second one, and no marker of an option this pool never sets"""
    b = '_' + base + '_'
    c = CELL[x['cell']]
    sw = {'_nope_': x['pe'] == '0', '_nomem_': x['cond'] == NML, '_nshuf_': x['cond'] == NSH, '_nqu_': x['cond'] == NQU,
          '_mbval_': x['val'] == '1', '_tp_': 'stride' in c}
    if any(len(re.findall(f'(?={re.escape(m)})', b)) != int(w) for m, w in sw.items()):
        return False
    num = {'ntrep': ['4'] if x['cond'] == NTR else [], 'ts': [c['stride']] if 'stride' in c else [],
           'lpad': [c['lpad']] if 'lpad' in c else []}
    if any(re.findall(rf'(?<=_){k}(\d+)(?=_)', b) != w for k, w in num.items()):
        return False
    return not any(m in b for m in FORBID)


def folder_ok(d, x, suite, s):
    p = d.get('dir', '')
    return (p == os.path.normpath(p) and '/../' not in p and f'/{suite}/MITBIH/' in p and f'+{tag_of(x)}+seed{s}+' in p
            and os.path.basename(p).startswith(f'seed{s}_') and markers_ok(os.path.basename(p), x))


def under(p, root):
    """p is a real folder below root: no link on the way, the resolved path inside the resolved root"""
    rp, rr = os.path.realpath(p), os.path.realpath(root)
    return os.path.isdir(p) and rp == os.path.abspath(p) and os.path.commonpath([rp, rr]) == rr and rp != rr


def row_hash(rows):
    h = hashlib.sha256()
    for s in S3:
        h.update((' '.join(f'{k}={v}' for k, v in rows[s].items()) + '\n').encode())
    return h.hexdigest()


def load_stored(cls, key):
    suite, x, sha = STORED[key]
    out = {}
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        if not match(d, x):
            continue
        s = d.get('seed')
        where = f'{suite} {x["cond"]} seed {s} (stored {key})'
        if s not in S3:
            stop(f'{where}: unexpected seed')
        if s in out:
            stop(f'{where}: duplicate seed')
        check_row(d, x, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want {sha})')
        if not folder_ok(d, x, suite, s):
            stop(f'{where}: run folder name outside the suite / without its tag {tag_of(x)} / markers {need_of(x)}: {d.get("dir")}')
        out[s] = d
    if set(out) != set(S3):
        stop(f'{suite} {x["cond"]} (stored {key}): seeds {sorted(out)} (want {list(S3)})')
    if key not in STORED_HASH:
        stop(f'stored {key}: no content hash registered')
    if row_hash(out) != STORED_HASH[key]:
        stop(f'{suite} {x["cond"]} (stored {key}): the rows differ from the content fixed at registration (hash {row_hash(out)[:12]})')
    return out


def load_new(cls, suite, sha):
    specs = NEW[suite]
    out = {k: {} for k in specs}
    seen = set()
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        s = d.get('seed')
        where = f'{suite} {d.get("cond")} seed {s} pe {d.get("pe")} val {d.get("val")} patch {d.get("patch")}'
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
        if not folder_ok(d, x, suite, s):
            stop(f'{where}: run folder outside the suite / without its tag {tag_of(x)} / markers {need_of(x)}: {d.get("dir")}')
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
             pos_emb=False, keep_ratio=0.15, model='myModel')


def expect_cfg(x, s):
    c = CELL[x['cell']]
    e = dict(PROTO)
    e.update(seed=int(s), ssa_pe=int(x['pe']), mitbih_val=(x['val'] == '1'), patch_size=int(c.get('patch', 32)),
             token_step=int(c.get('stride', 0)), token_pad=(1 if 'stride' in c else 0), token_lpad=int(c.get('lpad', 0)),
             neo_memoryless=(x['cond'] == NML), neo_shuffle=(x['cond'] == NSH), neo_query_u0=(1 if x['cond'] == NQU else 0),
             neo_trep=(4 if x['cond'] == NTR else 0), neuron_all='lif')
    if x['cond'] == SF:
        e.update(hippo_ssa=True, alpha=0.1)
    else:
        e.update(hippo_ssa=False, hippo_xattn=True, hippo_xattn_mode='query', neo_neuron='pop_lif', neo_readout='memd', neo_res='ms',
                 alpha=0.0, pop_taus='4,8,16,32')
    return e


def same(g, v):
    if v is None:
        return g is None
    if isinstance(v, bool):
        return isinstance(g, bool) and g == v
    if isinstance(v, (int, float)):
        return isinstance(g, (int, float)) and not isinstance(g, bool) and float(g) == float(v)
    return g == v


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
    bad = {k: (cfg.get(k, '<absent>'), v) for k, v in expect_cfg(x, s).items() if k not in cfg or not same(cfg[k], v)}
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {bad}')
    h = hashlib.sha256()
    with open(wp, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_same(sha):
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', '-C', top, 'diff', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    ch = [f for f in r.stdout.split() if '/results/' not in f and '/qa_2026' not in f and f not in NONTRAIN]
    if ch:
        stop(f'training code at {sha} differs from {BASE_SHA}: {ch[:6]}')
    return True


def tag_sha():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'pre-registration tag {TAG} not found (pass --sha)')
    return r.stdout.strip()


def gates(cls, sha):
    rows = strict_raw(os.path.join(cls, GM, 'raw.txt'))
    if len(rows) != len(GATES):
        stop(f'{GM}: {len(rows)} rows, want {len(GATES)}')
    out = []
    for x, key in GATES:
        m = [d for d in rows if match(d, x)]
        if len(m) != 1 or m[0].get('seed') != '42':
            stop(f'{GM}: {len(m)} rows for {x["cond"]} val {x["val"]} (want 1, seed 42)')
        g, r = m[0], load_stored(cls, key)['42']
        where = f'gate {x["cond"]} val {x["val"]}'
        check_row(g, x, where)
        if g.get('sha') != sha:
            stop(f'{where}: sha {g.get("sha")} (want the registering commit {sha})')
        if not folder_ok(g, x, GM, '42'):
            stop(f'{where}: run folder outside {GM} / without its tag: {g.get("dir")}')
        free = {'time_s', 'sha', 'dir'}
        if set(g) != set(r):
            stop(f'{where}: fields differ from the stored row: {sorted(set(g) ^ set(r))}')
        diff = sorted(k for k in g if k not in free and g[k] != r[k])
        if diff:
            stop(f'{where}: differs from the stored {STORED[key][0]} row in {diff[:8]} '
                 f'({ {k: (g[k], r[k]) for k in diff[:4]} })')
        out.append(dict(cond=x['cond'], val=x['val'], stored=STORED[key][0], stored_sha=r['sha'], fields=len(g) - len(free),
                        f1=g['f1'], val_f1=g.get('val_f1')))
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
    """A - B on `key` (%p) with the n-seed rule, the adoption bar, and the rounding check (F1 and energy moved independently by half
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
    """per-seed difference of two comparisons a - b (same seeds); +-0.5 %p and the n-seed sign count"""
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


def cause(a2, a3, a1):
    ctx, cnt = a2['c32_c8'], a3['n_ctx8']
    if 'stable' != ctx['rounding'] or 'stable' != cnt['rounding']:
        pre = 'withheld (rounding boundary): '
    else:
        pre = ''
    c, n = ctx['verdict'] == 'better', cnt['verdict'] == 'worse'
    lab = ('both: fewer samples per token lower the validation macro-F1 at 24 end points, and at 8 samples per token 46 end points are '
           'lower than 24' if c and n else
           'samples per token (with the overlap that follows from it): at the same 24 end points 32 samples per token are clearly better '
           'than 8, and at 8 samples per token 46 end points are not clearly lower than 24' if c else
           'number of token end points: at 8 samples per token 46 end points are clearly lower than 24, and at 24 end points 32 samples '
           'per token are not clearly better than 8' if n else
           'not identified at 24 end points (neither of the two registered explanations is supported)')
    drop = a1['c8']['verdict']
    return pre + lab + f"; c8 - b11: {drop} ({a1['c8']['mean_d']:+.2f} %p)"


def kept(c):
    """accuracy kept against a reference (an operating rule, not a non-inferiority test): mean >= -0.1 %p and >= 2 of 3 seeds
    >= -0.1 %p. None when the answer flips within the output rounding."""
    def k(sh):
        d = [x + sh * b for x, b in zip(c['d'], c['bound'])]
        return st.mean(d) >= -0.1 and sum(v >= -0.1 for v in d) >= NEED[len(d)]
    r = k(0)
    return r if k(1) == r and k(-1) == r else None


def direction(G, a9, a8):
    """registered decision rule for the next structural step (item 2), from the validation readings at c8 (24 end points, 8 samples
    per token) with the relative position bias on: the candidate is the c8 model with the bias. m = model - memoryless, n = model -
    Neocortex removed, s = candidate - Spikformer(DE) with the bias on the same tokens, a = candidate - the stored 11-token model
    (b11, no bias). The label speaks about 8-sample tokens only; the other gaps with the bias on are listed beside it."""
    m, n = reading(G['c8']['1']['mem']), reading(G['c8']['1']['neo'])
    s, a = a8['c8']['F1_D1'], a9['c8']
    ks, ka = kept(s), kept(a)
    wh = m.startswith('withheld') or n.startswith('withheld')
    m, n = m.split(': ')[-1], n.split(': ')[-1]
    if m == 'shown':
        wh = wh or ks is None or ka is None or s['rounding'] != 'stable' or a['rounding'] != 'stable'
        if ks and ka:
            lab = ('short tokens: a memory gain beyond the position bias is shown at 8-sample tokens and the candidate keeps the '
                   'accuracy of both references (mean >= -0.1 %p and 2 of 3 seeds >= -0.1 %p against Spikformer(DE) with the bias on '
                   'the same tokens and against the 11-token model) -> test the short-token setting on the stored protocol first')
        elif s['verdict'] == 'worse' or a['verdict'] == 'worse':
            lab = ('dual resolution: a memory gain beyond the position bias is shown at 8-sample tokens, but the candidate is clearly '
                   'below the 11-token model or Spikformer(DE) with the bias -> keep the 11 attention tokens and read the Neocortex '
                   'at a finer step first')
        else:
            lab = ('undecided: a memory gain beyond the position bias is shown at 8-sample tokens, but the candidate neither keeps '
                   'the accuracy of both references nor is clearly below one -> no direction from this stage')
    elif m == 'bar only':
        lab = ('weak: the memory gap with the bias on passes the adoption bar only (no clear difference) -> no structural claim from '
               'this stage; dual resolution stays a candidate that needs its own decisive control')
    elif n == 'shown':
        lab = ('no memory-claim extension at 8-sample tokens: with the bias on the model is clearly above the Neocortex-removed '
               'control but not above the memoryless one -> the gain can come from the extra transform / depth / query path, not '
               'from the carried state')
    else:
        lab = ('no basis at 8-sample tokens for extending the memory claim: with the bias on neither the memory gap nor the '
               'Neocortex-removal gap is shown -> raising the number of tokens alone is not supported by this stage (other '
               'candidates are judged by their own gaps, listed beside)')
    oth = ', '.join(f'{c} {k} {reading(G[c]["1"][k])}' for c, k in (('c8', 'ord'), ('c32', 'mem'), ('c32', 'neo'), ('c32', 'ord')))
    kp = lambda v: 'withheld' if v is None else 'kept' if v else 'not kept'     # noqa: E731
    return ('withheld (rounding boundary): ' if wh else '') + lab + (
        f" [m {m} {G['c8']['1']['mem']['mean_d']:+.2f}, n {n} {G['c8']['1']['neo']['mean_d']:+.2f}, "
        f"s {s['verdict']} {s['mean_d']:+.2f} ({kp(ks)}), a {a['verdict']} {a['mean_d']:+.2f} ({kp(ka)}) %p; "
        f"other gaps with the bias on: {oth}]")


def dose(a2):
    def mono(sh):
        ok = True
        for c in (a2['c16_c8'], a2['c32_c16']):
            d = [x + sh * b for x, b in zip(c['d'], c['bound'])]
            ok = ok and st.mean(d) > 0 and sum(v > 0 for v in d) >= 2
        return ok
    r = mono(0)
    lab = 'monotone (8 < 16 < 32 samples per token: both steps positive in the mean and in >= 2 of 3 seeds)' if r else 'not monotone'
    return lab if mono(1) == r and mono(-1) == r else 'withheld (rounding boundary): ' + lab


def stab(c3, c5):
    """3-seed vs 5-seed verdict of one gap; `same` is None when either verdict is on a rounding boundary"""
    und = c3['rounding'] != 'stable' or c5['rounding'] != 'stable'
    return dict(three=c3['verdict'], three_rounding=c3['rounding'], five=c5['verdict'], five_rounding=c5['rounding'],
                same=None if und else c3['verdict'] == c5['verdict'])


# ---------------------------------------------------------------- build
def build(cls, sha, check_code=True, check_art=True):
    del FLAGS[:]
    if check_code:
        code_same(sha)
    g = gates(cls, sha)
    Sx = {k: load_stored(cls, k) for k in STORED}
    Nw = {}
    for su in NEW:
        Nw[su] = load_new(cls, su, sha)
    W = {}
    if check_art:
        for su in NEW:
            for k, (x, seeds) in NEW[su].items():
                for s in seeds:
                    d = Nw[su][k][s]
                    W[d['dir']] = artifacts(d, x, s, f'{su} {k} seed {s}', os.path.join(cls, '..', 'log', su))
    A, Ab = Nw[SV], Nw[SVB]
    o = dict(sha=sha, gates=g, rows=sum(len(seeds) for su in NEW for _, seeds in NEW[su].values()), weights_sha256=W)
    # ---- part A
    cells = dict(b11=Sx['b11'], p8=Sx['p8'], lp=Sx['lp'], c8=A['c8F0'], c16=A['c16F0'], c32=A['c32F0'])
    a = {}
    for key, nm in (('val_f1', 'val'), ('f1', 'test')):
        c3 = lambda X, Y, w: cmp(X, Y, S3, key, f'A {nm} {w}')    # noqa: E731
        a1 = {k: c3(cells[k], cells['b11'], f'{k}-b11') for k in ('c8', 'c16', 'c32', 'p8', 'lp')}
        a2 = dict(c32_c8=c3(cells['c32'], cells['c8'], 'c32-c8'), c16_c8=c3(cells['c16'], cells['c8'], 'c16-c8'),
                  c32_c16=c3(cells['c32'], cells['c16'], 'c32-c16'), lp_p8=c3(cells['lp'], cells['p8'], 'lp-p8'))
        a3 = dict(n_ctx8=c3(cells['p8'], cells['c8'], 'p8-c8'), n_ctx32=c3(cells['lp'], cells['c32'], 'lp-c32'),
                  b11_c32=c3(cells['b11'], cells['c32'], 'b11-c32'))
        a4 = inter(a2['lp_p8'], a2['c32_c8'], 'samples-per-token effect larger at 46 end points',
                   'samples-per-token effect smaller at 46 end points', f'A {nm} A4')
        G = {}
        for c in ('c8', 'c32'):
            G[c] = {}
            for pe, R in (('0', A), ('1', Ab)):
                F = R[f'{c}F{pe}']
                G[c][pe] = dict(mem=c3(F, R[f'{c}M{pe}'], f'{c} pe{pe} mem'), neo=c3(F, R[f'{c}U{pe}'], f'{c} pe{pe} neo'),
                                ord=c3(F, R[f'{c}S{pe}'], f'{c} pe{pe} ord'))
        G['b11'] = {'0': dict(mem=c3(Sx['b11'], Sx['n11'], 'b11 mem'), neo=c3(Sx['b11'], Sx['u11'], 'b11 neo'))}
        G['lp'] = {'0': dict(mem=c3(Sx['lp'], Sx['lpn'], 'lp mem'), neo=c3(Sx['lp'], Sx['lpu'], 'lp neo'))}
        a6 = {c: {m: c3(Ab[f'{c}{m}1'], A[f'{c}{m}0'], f'{c} {m} bias') for m in 'FMUSD'} for c in ('c8', 'c32')}
        a9 = {c: c3(Ab[f'{c}F1'], Sx['b11'], f'{c} bias on - b11') for c in ('c8', 'c32')}
        a8 = {c: dict(F0_D0=c3(A[f'{c}F0'], A[f'{c}D0'], f'{c} F0-D0'), F1_D1=c3(Ab[f'{c}F1'], Ab[f'{c}D1'], f'{c} F1-D1'),
                      F0_D1=c3(A[f'{c}F0'], Ab[f'{c}D1'], f'{c} F0-D1')) for c in ('c8', 'c32')}
        a7 = dict(beyond_pe={c: {k: reading(G[c]['1'][k]) for k in ('mem', 'neo', 'ord')} for c in ('c8', 'c32')},
                  short_token={k: inter(G['c8']['1'][k], G['c32']['1'][k], 'gap larger at 8-sample tokens',
                                        'gap smaller at 8-sample tokens', f'A {nm} short {k}') for k in ('mem', 'neo', 'ord')},
                  short_token_nobias={k: inter(G['c8']['0'][k], G['c32']['0'][k], 'gap larger at 8-sample tokens',
                                               'gap smaller at 8-sample tokens', f'A {nm} short0 {k}') for k in ('mem', 'neo', 'ord')},
                  bias_on_gap={c: {k: inter(G[c]['1'][k], G[c]['0'][k], 'gap larger with the bias', 'gap smaller with the bias',
                                            f'A {nm} {c} bias-gap {k}') for k in ('mem', 'neo', 'ord')} for c in ('c8', 'c32')})
        a[nm] = dict(A1=a1, A2=a2, A3=a3, A4=a4, A5=G, A6=a6, A7=a7, A8=a8, A9=a9)
        if nm == 'val':
            a['cause'] = cause(a2, a3, a1)
            a['dose'] = dose(a2)
            a['direction'] = direction(G, a9, a8)
    o['A'] = a
    # ---- part B
    T, Tb = Nw[ST], Nw[STB]
    M = {f'{m}0': {**Sx[f'{m}0'], **T[f'{m}0']} for m in 'FMSURD'}
    M.update({f'{m}1': {**Sx[f'{m}1'], **Tb[f'{m}1']} for m in 'FMUD'})
    M.update(S1=Tb['S1'], R1=Tb['R1'])
    for k, v in M.items():
        if set(v) != set(S5):
            stop(f'part B {k}: seeds {sorted(v)} (want {list(S5)})')
    GP = dict(ord='S', mem='M', tn='R', neo='U', sf='D')
    b = dict(B1={}, B1_3seed={}, B3={}, B3_3seed={}, B4={})
    for pe in '01':
        b['B1'][pe] = {k: cmp(M[f'F{pe}'], M[f'{m}{pe}'], S5, 'f1', f'B pe{pe} {k}') for k, m in GP.items()}
        b['B1_3seed'][pe] = {k: cmp(M[f'F{pe}'], M[f'{m}{pe}'], S3, 'f1', f'B3 pe{pe} {k}') for k, m in GP.items()}
    for m in 'FSMRUD':
        b['B3'][m] = cmp(M[f'{m}1'], M[f'{m}0'], S5, 'f1', f'B bias {m}')
        b['B3_3seed'][m] = cmp(M[f'{m}1'], M[f'{m}0'], S3, 'f1', f'B3 bias {m}')
    b['new2'] = {pe: {k: st.mean(b['B1'][pe][k]['d'][len(S3):]) for k in GP} for pe in '01'}
    b['new2_bias'] = {m: st.mean(b['B3'][m]['d'][len(S3):]) for m in 'FSMRUD'}
    b['B4'] = {k: inter(b['B1']['1'][k], b['B1']['0'][k], 'gap larger with the bias', 'gap smaller with the bias', f'B4 {k}') for k in GP}
    b['B5'] = dict(F0_D1=cmp(M['F0'], M['D1'], S5, 'f1', 'B5 F0-D1'), M1_F0=cmp(M['M1'], M['F0'], S5, 'f1', 'B5 M1-F0'),
                   U1_F0=cmp(M['U1'], M['F0'], S5, 'f1', 'B5 U1-F0'))
    b['beyond_pe'] = {k: reading(b['B1']['1'][k]) for k in GP}
    b['no_bias'] = {k: reading(b['B1']['0'][k]) for k in GP}
    b['stability'] = {pe: {k: stab(b['B1_3seed'][pe][k], b['B1'][pe][k]) for k in GP} for pe in '01'}
    o['B'] = b
    allc = dict(M)
    allc.update({f'A:{k}': Sx[k] for k in ('b11', 'n11', 'u11', 'p8', 'lp', 'lpn', 'lpu')})
    allc.update({f'A:{k}': v for su in (SV, SVB) for k, v in Nw[su].items()})
    cl = {k: {s: dict(f1=float(d['f1']), val_f1=(float(d['val_f1']) if 'val_f1' in d else None), syn_energy_uJ=float(d['syn_energy_uJ']),
                      rho_neo=d.get('rho_neo'), time_s=int(float(d['time_s'])), params=int(float(d['params'])), dir=d['dir'])
              for s, d in rows.items()} for k, rows in allc.items()}
    o['cells'] = cl
    o['rounding_flags'] = list(FLAGS)
    return o


# ---------------------------------------------------------------- output
def ds(c):
    return ' / '.join(f'{x:+.2f}' for x in c['d'])


def rb(c):
    return '' if c['rounding'] == 'stable' else ' (rounding boundary)'


def crow(name, c):
    return f"| {name} | {ds(c)} | {c['mean_d']:+.2f} | {c['verdict']} | {c['energy_x']:.3f}x | {c['bar']} |{rb(c)}"


def crow3(name, c, c3, n2):
    return (f"| {name} | {ds(c)} | {c['mean_d']:+.2f} | {c['verdict']}{rb(c)} | {c['energy_x']:.3f}x | {c['bar']} | "
            f"{c3['verdict']} ({c3['mean_d']:+.2f}){rb(c3)} | {n2:+.2f} |")


def irow(name, c):
    return f"| {name} | {ds(c)} | {c['mean']:+.2f} | {c['verdict']} |{rb(c)}"


def markdown(o):
    a, b = o['A'], o['B']
    v = a['val']
    L = [f"# qa15 (MIT-BIH): token end points x samples per token, Neocortex gaps with / without the position bias, 5 seeds (sha {o['sha']})",
         '', f"Gates PASS: {len(o['gates'])} rows, seed 42, each = its stored row in every field but time_s / sha / dir "
         f"({', '.join(g['cond'] + (' (val)' if g['val'] == '1' else '') for g in o['gates'])}). {o['rows']} new rows read; "
         f"{len(o['weights_sha256'])} run folders checked (config.pt, weight file).", '',
         '## Part A, validation stage (validation macro-F1, seeds 42 / 7 / 2026)', '',
         '| comparison | per seed (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    for k, nm in (('c8', 'A1 c8 (24 end points, 8 samples) - b11'), ('c16', 'A1 c16 (24, 16 samples) - b11'),
                  ('c32', 'A1 c32 (24, 32 samples) - b11'), ('p8', 'A1 p8 (46, 8 samples) - b11 (stored)'),
                  ('lp', 'A1 lp (46, 32 samples) - b11 (stored)')):
        L.append(crow(nm, v['A1'][k]))
    for k, nm in (('c32_c8', 'A2 24 end points: 32 - 8 samples'), ('c16_c8', 'A2 24 end points: 16 - 8 samples'),
                  ('c32_c16', 'A2 24 end points: 32 - 16 samples'), ('lp_p8', 'A2 46 end points: 32 - 8 samples (stored)')):
        L.append(crow(nm, v['A2'][k]))
    for k, nm in (('n_ctx8', 'A3 8 samples: 46 - 24 end points (p8 - c8)'), ('n_ctx32', 'A3 32 samples: 46 - 24 end points (lp - c32)'),
                  ('b11_c32', 'A3 32 samples: 11 tokens - 24 end points (b11 - c32)')):
        L.append(crow(nm, v['A3'][k]))
    L += ['', '| interaction | per seed (%p) | mean | verdict |', '|---|---|---|---|', irow('A4 (lp - p8) - (c32 - c8)', v['A4']), '',
          f"label (more samples per token at the same end points; not a single-cause identification): {a['cause']}", '',
          f"samples-per-token steps: {a['dose']}", '',
          '### A5 Neocortex gaps (validation macro-F1)', '', '| cell, bias | gap | per seed (%p) | mean | verdict | energy | bar |',
          '|---|---|---|---|---|---|---|']
    GN = dict(mem='model - memoryless', neo='model - Neocortex removed', ord='model - order-shuffled')
    for c, cn in (('c8', '24 end points, 8 samples'), ('c32', '24 end points, 32 samples')):
        for pe in '01':
            for k in ('mem', 'neo', 'ord'):
                L.append(crow(f"{cn}, bias {'on' if pe == '1' else 'off'} | {GN[k]}", v['A5'][c][pe][k]))
    for c, cn in (('b11', '11 tokens (stored)'), ('lp', '46 end points, 32 samples (stored)')):
        for k in ('mem', 'neo'):
            L.append(crow(f'{cn}, bias off | {GN[k]}', v['A5'][c]['0'][k]))
    L += ['', '### A6 bias effect (bias on - bias off, validation macro-F1)', '', '| cell | model | per seed (%p) | mean | verdict | energy | bar |',
          '|---|---|---|---|---|---|---|']
    MN = dict(F='model', M='memoryless', U='Neocortex removed', S='order-shuffled', R='per-token repeat', D='Spikformer(DE)')
    for c in ('c8', 'c32'):
        for m in 'FMUSD':
            L.append(crow(f'{c} | {MN[m]}', v['A6'][c][m]))
    L += ['', '### A8 model - Spikformer(DE) on the same tokens (validation macro-F1)', '',
          '| cell | comparison | per seed (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|---|']
    SN = dict(F0_D0='both without the bias', F1_D1='both with the bias', F0_D1='model without the bias - Spikformer(DE) with the bias')
    for c in ('c8', 'c32'):
        for k in SN:
            L.append(crow(f'{c} | {SN[k]}', v['A8'][c][k]))
    L += ['', '### A9 cells with the bias on - the stored 11-token model without bias (validation macro-F1)', '',
          '| cell | per seed (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    for c in ('c8', 'c32'):
        L.append(crow(f'{c} with the bias - b11', v['A9'][c]))
    L += ['', f"direction label: {a['direction']}", '', '### A7 readings', '']
    for c in ('c8', 'c32'):
        L.append(f"- gaps with the bias on at {c}: " + ', '.join(f'{GN[k]}: {v["A7"]["beyond_pe"][c][k]}' for k in ('mem', 'neo', 'ord')))
    L += ['', '| interaction | per seed (%p) | mean | verdict |', '|---|---|---|---|']
    for k in ('mem', 'neo', 'ord'):
        L.append(irow(f'bias on: gap(c8) - gap(c32), {GN[k]}', v['A7']['short_token'][k]))
    for k in ('mem', 'neo', 'ord'):
        L.append(irow(f'bias off: gap(c8) - gap(c32), {GN[k]}', v['A7']['short_token_nobias'][k]))
    for c in ('c8', 'c32'):
        for k in ('mem', 'neo', 'ord'):
            L.append(irow(f'{c}: gap(bias on) - gap(bias off), {GN[k]}', v['A7']['bias_on_gap'][c][k]))
    t = a['test']
    L += ['', '### report only: the same comparisons on the test file (models trained on 80 % of the training file)', '',
          '| comparison | per seed (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    for k in ('c8', 'c16', 'c32', 'p8', 'lp'):
        L.append(crow(f'{k} - b11', t['A1'][k]))
    for k in ('c32_c8', 'c16_c8', 'c32_c16', 'lp_p8'):
        L.append(crow(k.replace('_', ' - '), t['A2'][k]))
    for c in ('c8', 'c32'):
        for pe in '01':
            for k in ('mem', 'neo', 'ord'):
                L.append(crow(f"{c}, bias {'on' if pe == '1' else 'off'}: {GN[k]}", t['A5'][c][pe][k]))
    for c in ('c8', 'c32'):
        for k in SN:
            L.append(crow(f'{c}: model - Spikformer(DE), {SN[k]}', t['A8'][c][k]))
    L += ['', '## Part B, stored protocol (test macro-F1, 11 tokens, seeds 42 / 7 / 2026 / 123 / 1024)', '',
          '| gap | per seed (%p) | mean | verdict (5 seeds) | energy | bar | verdict (3 seeds) | mean of seeds 123 / 1024 |',
          '|---|---|---|---|---|---|---|---|']
    BN = dict(ord='model - order-shuffled', mem='model - memoryless', tn='model - per-token repeat', neo='model - Neocortex removed',
              sf='model - Spikformer(DE)')
    for pe in '01':
        for k in BN:
            L.append(crow3(f"bias {'on' if pe == '1' else 'off'}: {BN[k]}", b['B1'][pe][k], b['B1_3seed'][pe][k], b['new2'][pe][k]))
    L += ['', '| bias effect (on - off) | per seed (%p) | mean | verdict (5 seeds) | energy | bar | verdict (3 seeds) | mean of seeds 123 / 1024 |',
          '|---|---|---|---|---|---|---|---|']
    for m in 'FSMRUD':
        L.append(crow3(MN[m], b['B3'][m], b['B3_3seed'][m], b['new2_bias'][m]))
    L += ['', '| interaction gap(bias on) - gap(bias off) | per seed (%p) | mean | verdict |', '|---|---|---|---|']
    for k in BN:
        L.append(irow(BN[k], b['B4'][k]))
    L += ['', '| report only | per seed (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|',
          crow('model without bias - Spikformer(DE) with bias', b['B5']['F0_D1']),
          crow('memoryless with bias - model without bias', b['B5']['M1_F0']),
          crow('Neocortex removed with bias - model without bias', b['B5']['U1_F0']), '',
          'readings, bias on: ' + ', '.join(f'{BN[k]}: {b["beyond_pe"][k]}' for k in BN), '',
          'readings, bias off: ' + ', '.join(f'{BN[k]}: {b["no_bias"][k]}' for k in BN), '',
          '3-seed vs 5-seed verdict: ' + '; '.join(
              f"bias {'on' if pe == '1' else 'off'} {BN[k]}: " + ('undetermined (rounding boundary)' if b['stability'][pe][k]['same'] is None
                                                               else 'same' if b['stability'][pe][k]['same'] else 'changed')
              for pe in '01' for k in BN), '',
          '## cells', '', '| model | macro-F1 % per seed (validation for part A, test for part B) | energy uJ (mean) | Neocortex firing (mean) |',
          '|---|---|---|---|']
    for k, rows in o['cells'].items():
        key = 'val_f1' if k.startswith('A:') else 'f1'
        seeds = [s for s in S5 if s in rows]
        f = ' / '.join(f'{100 * rows[s][key]:.2f}' for s in seeds)
        e = st.mean(rows[s]['syn_energy_uJ'] for s in seeds)
        rh = [float(rows[s]['rho_neo']) for s in seeds if rows[s]['rho_neo'] not in (None, 'None')]
        L.append(f"| {k} | {f} | {e:.2f} | {(f'{st.mean(rh):.4f}' if rh else '-')} |")
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', default=None, help='registering commit (default: the pre-registration tag)')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows load, the code at --sha is the qa13 one')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the 7 reproduction gates')
    ap.add_argument('--no-artifacts', action='store_true', help='skip config.pt / weight files (re-judging committed rows elsewhere)')
    ap.add_argument('--no-code-check', action='store_true', help='skip the git comparison with 6ea4f79c1 (tests)')
    a = ap.parse_args()
    sha = a.sha or tag_sha()
    if a.precheck or a.gate_only:
        for k in STORED:
            load_stored(a.cls, k)
        if not a.no_code_check:
            code_same(sha)
        if a.precheck:
            print(f'PRECHECK PASS: {len(STORED)} stored conditions load (seeds 42 / 7 / 2026, registered sha), '
                  + ('the code comparison was skipped (--no-code-check)' if a.no_code_check else f'training code at {sha} = {BASE_SHA}'))
            return
        g = gates(a.cls, sha)
        print(f'GATE PASS: {len(g)} rows = their stored rows (' + ', '.join(f"{x['cond']} v{x['val']} f1 {x['f1']}" for x in g) + f'), sha {sha}')
        return
    o = build(a.cls, sha, check_code=not a.no_code_check, check_art=not a.no_artifacts)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    open(os.path.join(a.out, f'{OUTN}-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(a.out, f'{OUTN}-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
