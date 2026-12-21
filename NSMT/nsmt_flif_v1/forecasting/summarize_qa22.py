"""MODI 2026-12-21 (qa22 / E24; user request 12-21 "세 task 성능을 올릴 값싼 방법 - multi-timescale query를 시도해보자"; pre-registered in
docs/MODI_PROJECT_LOG.md): judge of the validation-stage screen of the multi-timescale query (classification/model.py --neo_mtq).

  F     rd_pop_lif_memd       pop LIF (na), the memd query (the last Neocortex layer's reset-before soma membrane)
  MQ-m  rd_pop_lif_memd_mtqm  the K = 4 branches (tau 4 / 8 / 16 / 32) of the last layer -> 4 contiguous blocks of query channels;
                              block k's query = branch k's state (non-resetting)
  MQ-s  rd_pop_lif_memd_mtqs  each unit's soma reads its block's branch only; the query stays the reset-before soma membrane

Read. Accuracy: validation only (no test accuracy column is used by any verdict -- MIT-BIH f1 / acc / precision / sensitivity,
ETT mse / mae / last_*); energy: the registered syops estimate on the test inputs; gates: every RESULT field by string.
  MIT-BIH  val_f1 = macro-F1 on the validation fold (VAL=1: fold 0 of a stratified 5-fold split of the beat-level training file) with
           the last-epoch weights (30-epoch cosine); relative position bias off (pe0) and on (pe1); seeds 42 / 7 / 2026
  ETT      val_loss_best = the lowest validation L1 of the run (the early-stopping criterion), rule (b) training (PATIENCE 3, one
           validation per epoch); ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026 = 12 pairs per variant. F = the stored qa21 rows
  energy   total_fft_uJ = synapse + neuron energy estimate of the same code (syops + FiringRateRecorder), measured on the test inputs
           (ETT: the best-validation checkpoint, not last_total_fft_uJ); a relative cost estimate, not an accuracy reading
  gates    G1 / G2 compare every RESULT field (test columns included) as strings; a mismatch prints field names only

Registered rules (two verdicts always; values = the printed 6-decimal strings, exact rational arithmetic):
  MIT-BIH, per variant and bias setting, d_s = 100 (val_f1_V - val_f1_F) %p, s = 3 seeds:
    label  better: mean >= +0.5 and >= 2 / 3 seeds d > 0; worse: mean <= -0.5 and >= 2 / 3 seeds d < 0; else no clear difference
    bar    mean >= +0.1 and >= 2 / 3 seeds d > 0 (the screen bar)
  ETT, per variant, r = val_loss_best_V / val_loss_best_F - 1 over 12 pairs, R = mean r:
    label  better: R <= -1 % and >= 8 / 12 pairs r < 0; worse: R >= +1 % and >= 8 / 12 pairs r > 0; else no clear difference
    bar    R <= -0.5 % and >= 7 / 12 pairs r < 0
  energy   E = mean over the pairs of total_fft_uJ_V / total_fft_uJ_F; ok = E <= 1.5 in the whole rounding box, over = E > 1.5 in the
           whole box, else withheld. The condition applies to the setting whose bar is used.
  rounding every printed value v stands for [v - 5e-7, v + 5e-7]; a label or bar that changes anywhere in that box (both extreme
           corners, every seed's sign) is 'withheld'
  screen   per variant, in this order: a withheld label -> withheld; a worse label (MIT-BIH pe0, pe1, ETT) -> stop; at least one
           setting with its bar met and energy ok (both in the whole box) -> pass, even if another bar is withheld; a withheld bar
           (or energy withheld with the bar met) -> withheld; else stop. Pass = carried to a test-stage confirmation registered
           separately (both variants if both pass); not adoption and not evidence of a task improvement. Withheld = not carried;
           reported as withheld, no recomputation.
Fail-closed (exit 1, no verdict): a stored file / stored qa21 row whose sha256 differs from its pin, a qa21 line of a pinned cell that
is not its one RESULT (SKIP, a second RESULT; read by fields, any spacing / order), a data file whose sha256 differs (ETT DATA_SHA,
MIT-BIH MIT_DATA_SHA), a missing / duplicate / extra row, a SKIP, a row whose condition, seed, setting, suite, sha, fixed field, field
list (= the registered row format: the stored G1 row / the qa21 twin row) or run folder is not the registered one, a judged value
not printed with 6 decimals, a non-finite value, an ETT best:val:epochs that is not val_loss_best with epochs = min(best + 4, 50), a
RESULT value that differs from the run's own files (MIT-BIH best_log_0.csv epochs 0..29 and its last val_f1 / val_tot_acc,
final+result.csv total_fft_uJ; ETT log/best_epoch.txt, the best row of final+result.csv), a run folder with a link in any component,
a gate field that differs (every field but time_s / sha / dir), a logargs.txt that differs from its twin run's (MIT-BIH: the G1 run,
anchored by MIT_LA; ETT: the stored qa21 F run of the same cell and seed) in anything but paths / date and the varied option, or
whose save_result_path is not the row's run folder.
usage (forecasting/): python summarize_qa22.py --precheck --sha <s> | --gate-only --sha <s> | --sha <s> [--root <nsmt_flif_v1>] [--out d]
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = 'exp/nsmt-flif-neo-20261222-qa22-prereg'
B = 'rd_pop_lif_memd'
MQ = ('rd_pop_lif_memd_mtqm', 'rd_pop_lif_memd_mtqs')
NAME = {B: 'F', MQ[0]: 'MQ-m', MQ[1]: 'MQ-s'}
SEEDS = ('42', '7', '2026')
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
GM, GE = 'flif-v1-mitbih-qa22-repro', 'flif-v1-ett-qa22-repro'
SV, SVB, SE = 'flif-v1-mitbih-qa22v', 'flif-v1-mitbih-qa22vb', 'flif-v1-ett-qa22'
TASK = {GM: 'classification', SV: 'classification', SVB: 'classification', GE: 'forecasting', SE: 'forecasting'}
# stored rows, pinned by file sha256 (relative to --root, the nsmt_flif_v1 folder of the run worktree, unless absolute)
MIT_REF = ('classification/results/flif-v1-mitbih-qa15-repro/raw.txt',
           '942cd05a0fa4cc2760d7dc0e3980127947839068014e29ef2ead21530fc24ea6')   # the committed file (9cea663ae)
QA21_ETT = os.environ.get('QA22_QA21_RAW', '/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1/forecasting/results/'
                                            'flif-v1-ett-qa21orig/raw.txt')
# the 12 F rows of qa21 (rule (b), sha d717b462c) are pinned one by one (sha256 of the exact RESULT line, without its newline): the
# qa21 file is still growing (its AD / ETT pools append to other suites' files only, but its ETT file gets the other cells' rows)
QA21_ROWS = {                                                # sha256 of each qa21 F RESULT line (no newline), pinned 2026-12-22 00:17 KST
    ('ETTh1:720', '2026'): 'e6485a738aaabfd55102f07f834991e087a9142ac510599ba3c38a95f6ef7a49',
    ('ETTh1:720', '42'): 'ed7cc2dcaf24a2624ef90b1668480ceeca775e00fb18401dd8b402c20baaa9ea',
    ('ETTh1:720', '7'): 'afe154139574bbd3c61815159df088ee1cc570cdfdb207b1d59fd8a9c340f9a6',
    ('ETTh1:96', '2026'): 'f246f15899f66f47602f6c43e9a80b5708f208c509e3906174efce6b23c492fc',
    ('ETTh1:96', '42'): '256cab577155a22f8e8099e810bdaf357bb93322a8dd3ae0e17c4434fab9054f',
    ('ETTh1:96', '7'): 'a81fa2098b50b1d6bc6d18bbd5de5c3d64ec6c44f7d1ba47085c365cc80e107c',
    ('ETTm1:720', '2026'): '9ae583213f6e14c2d2d539b083c37fe755dc152c37958387835acba9c4f75651',
    ('ETTm1:720', '42'): '285a2d479588bab65395cba6743a2f686b5461aec1210acfff2c7cb0fec3fff5',
    ('ETTm1:720', '7'): 'c9f9e6d2c2757636d7802cd1300f5f06ae3f5122b3523b73638aa4023f113de4',
    ('ETTm1:96', '2026'): '5c4af74bdde771d25ae572c294012b9b7e853c08c7a9390e8581c529aae9b6dc',
    ('ETTm1:96', '42'): '60369343c72ea0d16e159761d6d0d2a0785ed35eec35f6bf60106b506cd3a515',
    ('ETTm1:96', '7'): '6eeb002183d4289c200e20f7d8efda7b7960afe3de3b36a0912c8d8c614bea0c',
}
# (pin note)                                               # {('ETTh1:96', '42'): sha256, ...}: filled from the finished rows before
QA21_RUN_SHA = 'd717b462c'                                   # the pre-registration tag (empty = fail-closed)
MIT_FIX = {'exp': 'nsmt_flif_v1_cls', 'dataset': 'MITBIH', 'lr': '0.01', 'val': '1', 'epochs': '30', 'epochs_run': '30', 'wdx': '1',
           'alpha': '0.5', 'aux': '0'}
ETT_FIX = {'exp': 'nsmt_flif_v1_ett_dual', 'seq_len': '96', 'drop': '0.1', 'wdx': '1', 'vpe': '1', 'hwd': '10', 'patience': '3', 'pe': '0'}
MIT_NUM = ('val_f1', 'val_tot_acc', 'total_fft_uJ', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'firing_rate', 'time_s', 'params')
ETT_NUM = ('val_loss_best', 'total_fft_uJ', 'syn_energy_uJ', 'syops_firing_rate', 'rho_neo', 'rho_hippo', 'time_s', 'params')
FREE = ('time_s', 'sha', 'dir')
# logargs.txt: every line must equal the twin run's line but these (paths / date; root_path is compared by its real path)
LA_FREE = ('date', 'save_result_path', 'save_log_path', 'save_model_state_path', 'root_path')
MTQ = {B: 'none', MQ[0]: 'member', MQ[1]: 'soma'}
MIT_LA = {'patch_size': '32', 'embed_dim': '384', 'num_heads': '8', 'mitbih_val': 'True', 'epoch': '30', 'lr': '0.01', 'seed': '42',
          'neo_mtq': 'none', 'ssa_pe': '0'}                   # the G1 run's logargs, the anchor of every MIT-BIH run
HALF = Fraction(1, 2000000)                                  # half of the last printed digit (6 decimals), exact
SIX = re.compile(r'\d+\.\d{6}')                              # the judged values must be printed with exactly 6 decimals
# data (P2-6 of Codex AK): ETT files of the run worktree (= summarize_qa21.DATA_SHA), MIT-BIH files under the G1 run's root_path
DATA_SHA = {'ETTh1.csv': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
            'ETTm1.csv': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'}
MIT_DATA_SHA = {'5class_mitbih_train_7_187.csv': '211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906',
                '5class_mitbih_test_3_187.csv': '39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2'}
ETT_EMAX = 50                                                # ETTh1 / ETTm1 epoch cap of run_ett_dual.sh (checked via the twin logargs)
KEYRE = re.compile(r'(?:^|\s)(ds|pl|cond|seed)=(\S+)')


class Fail(Exception):
    pass


def queue_table():
    """(suite, condition, setting, seed) of every registered line: 2 gates + 41."""
    t = [(GM, B, 'pe0', '42'), (GE, B, 'ETTh1:96', '42')]
    for c in MQ:
        for ds, pl in CELLS:
            for s in SEEDS:
                t.append((SE, c, f'{ds}:{pl}', s))
    for pe, su in (('pe0', SV), ('pe1', SVB)):
        for c in (B,) + MQ:
            for s in SEEDS:
                if not (pe == 'pe0' and c == B and s == '42'):
                    t.append((su, c, pe, s))
    return t


def line_key(l):
    """The registered key of a queue line (qa22_driver.sh)."""
    e = dict(x.split('=', 1) for x in l.split() if re.fullmatch(r'[A-Z]+=\S+', x))
    t = l.split()
    if 'run_mitbih4.sh' in l:
        return e['SUITE'], e['COND'], 'pe1' if e.get('PE') == '1' else 'pe0', t[-1]
    if 'run_ett_dual.sh' in l:
        return e['SUITE'], e['COND'], f'{t[-3]}:{t[-2]}', t[-1]
    raise Fail(f'unknown runner in {l!r}')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_line(ln, where):
    d = {}
    for tok in ln.split()[1:]:
        if '=' not in tok:
            raise Fail(f'{where}: token without = {tok!r}')
        k, v = tok.split('=', 1)
        if k in d:
            raise Fail(f'{where}: field {k} twice')
        d[k] = v
    return d


def parse(path):
    """RESULT rows as ordered dicts of strings; any SKIP line or malformed token fails."""
    rows = []
    for ln in open(path):
        ln = ln.rstrip('\n')
        if not ln.strip():
            continue
        if ln.startswith('SKIP'):
            raise Fail(f'{path}: SKIP line {ln[:120]}')
        if not ln.startswith('RESULT '):
            raise Fail(f'{path}: unexpected line {ln[:120]}')
        rows.append(parse_line(ln, path))
    return rows


def dec(v, what):
    try:
        x = Decimal(v)
    except Exception:
        raise Fail(f'{what}: not a number {v!r}')
    if not x.is_finite():
        raise Fail(f'{what}: not finite {v!r}')
    return x


def check_row(r, kind, cond, setting, seed, sha=None, where=''):
    fix = MIT_FIX if kind == 'mit' else ETT_FIX
    for k, v in fix.items():
        if r.get(k) != v:
            raise Fail(f'{where}: {k}={r.get(k)!r}, want {v!r}')
    if r.get('cond') != cond or r.get('seed') != seed:
        raise Fail(f'{where}: cond / seed {r.get("cond")} / {r.get("seed")}, want {cond} / {seed}')
    if kind == 'mit':
        if r.get('pe') != setting[-1]:
            raise Fail(f'{where}: pe={r.get("pe")}, want {setting[-1]}')
    else:
        ds, pl = setting.split(':')
        if (r.get('ds'), r.get('pl')) != (ds, pl):
            raise Fail(f'{where}: ds / pl {r.get("ds")} / {r.get("pl")}, want {ds} / {pl}')
    if sha is not None and r.get('sha') != sha:
        raise Fail(f'{where}: sha={r.get("sha")}, want {sha}')
    for k in (MIT_NUM if kind == 'mit' else ETT_NUM):
        if k not in r:
            raise Fail(f'{where}: no {k}')
        if k in ('rho_neo',) and r[k] == 'None':
            raise Fail(f'{where}: rho_neo None (a Neocortex model)')
        x = dec(r[k], f'{where} {k}')
        if k in ('val_f1', 'val_loss_best', 'total_fft_uJ') and not SIX.fullmatch(r[k]):
            raise Fail(f'{where}: {k}={r[k]!r} is not printed with 6 decimals')
        if k in ('val_f1', 'val_tot_acc') and not (0 < x <= 1):
            raise Fail(f'{where}: {k}={r[k]} outside (0, 1]')
        if k in ('val_loss_best', 'total_fft_uJ', 'syn_energy_uJ') and not x > 0:
            raise Fail(f'{where}: {k}={r[k]} not > 0')
        if k in ('val_loss_best', 'total_fft_uJ') and not x > HALF:
            raise Fail(f'{where}: {k}={r[k]} too small for the rounding box')
    if kind == 'ett':
        m = re.fullmatch(r'(\d+):(\d+\.\d{6}):(\d+)', r.get('best_epoch_val_epochs', ''))
        if not m:
            raise Fail(f'{where}: best_epoch_val_epochs={r.get("best_epoch_val_epochs")!r} (one validation per epoch: best:val:epochs)')
        b, n = int(m.group(1)), int(m.group(3))
        if m.group(2) != r['val_loss_best'] or n != min(b + 1 + int(ETT_FIX['patience']), ETT_EMAX) or b >= n:
            raise Fail(f'{where}: best_epoch_val_epochs={r["best_epoch_val_epochs"]} vs val_loss_best {r["val_loss_best"]}, '
                       f'want epochs = min(best + 4, {ETT_EMAX})')
    return r


def run_dir_ok(r, root, suite, where):
    d = r.get('dir', '')
    want = os.path.join(root, TASK[suite], 'log', suite) + os.sep
    if not (os.path.isabs(d) and os.path.normpath(d) == d and d.startswith(want) and os.path.isdir(d) and os.path.realpath(d) == d):
        raise Fail(f'{where}: run folder {d!r} is not a real folder under {want} (no link in any component)')
    for f in ('log/final+result.csv', 'logargs.txt'):
        q = os.path.join(d, f)
        if not (os.path.isfile(q) and os.path.realpath(q) == q and os.path.getsize(q) > 0):
            raise Fail(f'{where}: no real non-empty {f} in {d}')
    st = os.stat(d)
    return st.st_dev, st.st_ino


def logargs(d, where):
    """logargs.txt of a run folder -> {key: whole line} (key = text before the first '-'; the padding depends on the value only)."""
    p = os.path.join(d, 'logargs.txt')
    if not os.path.isfile(p):
        raise Fail(f'{where}: no logargs.txt in {d}')
    out = {}
    for ln in open(p):
        ln = ln.rstrip('\n')
        if not ln:
            continue
        k = ln.split('-', 1)[0]
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k) or k in out or not ln[len(k):].startswith('--'):
            raise Fail(f'{where}: logargs line {ln[:60]!r}')
        out[k] = ln
    return out


def la_value(la, k, where):
    if k not in la:
        raise Fail(f'{where}: logargs has no {k}')
    return la[k][len(k):].lstrip('-')


def la_compare(new, ref, where, vary=(), added=()):
    """every logargs line of new equals ref's, apart from LA_FREE, the keys in vary (the caller checks their values) and the keys in
    added (new options that ref's code did not have); same keys in the same order; root_path the same real folder"""
    kn = [k for k in new if k not in added]
    if kn != list(ref) or any(k not in new for k in added):
        raise Fail(f'{where}: logargs keys differ: only new {sorted(set(kn) - set(ref))[:4]} only twin {sorted(set(ref) - set(kn))[:4]}')
    bad = [k for k in kn if k not in LA_FREE and k not in vary and new[k] != ref[k]]
    if bad:
        raise Fail(f'{where}: logargs differ from the twin run in {bad[:5]}')
    a, b = (os.path.realpath(la_value(x, 'root_path', where)) for x in (new, ref))
    if a != b:
        raise Fail(f'{where}: root_path {a} != twin {b}')


def stored(root):
    """The pinned stored rows: MIT gate reference and the 12 qa21 F rows (ETTh1 / ETTm1 x H96 / H720 x 3 seeds)."""
    p = MIT_REF[0] if os.path.isabs(MIT_REF[0]) else os.path.join(root, MIT_REF[0])
    if sha256(p) != MIT_REF[1]:
        raise Fail(f'{p}: sha256 {sha256(p)} != pin {MIT_REF[1]}')
    m = [r for r in parse(p) if r.get('cond') == B and r.get('val') == '1' and r.get('seed') == '42' and r.get('pe') == '0']
    if len(m) != 1:
        raise Fail(f'{p}: {len(m)} F VAL=1 seed 42 rows, want 1')
    mref = check_row(m[0], 'mit', B, 'pe0', '42', sha='6de61f99b', where='stored MIT gate row')
    for fn, h in DATA_SHA.items():
        q = os.path.join(root, 'forecasting', 'dataset', 'ETT-small', fn)
        if not os.path.isfile(q) or sha256(q) != h:
            raise Fail(f'{q}: missing or sha256 != the registered (= qa21) data hash')
    want = {(f'{ds}:{pl}', s) for ds, pl in CELLS for s in SEEDS}
    if set(QA21_ROWS) != want:
        raise Fail(f'QA21_ROWS pins {len(QA21_ROWS)} rows, want the 12 F rows')
    ett = {}
    # every line is read by its fields (any spacing / order); a pinned cell needs exactly one RESULT and no other line (SKIP ...)
    res = {k: [] for k in want}
    for ln in (x.rstrip('\n') for x in open(QA21_ETT)):
        if not ln.strip():
            continue
        f = {}
        for k, v in KEYRE.findall(ln):
            if k in f:
                raise Fail(f'{QA21_ETT}: field {k} twice in {ln[:100]!r}')
            f[k] = v
        if f.get('cond') != B or (f.get('ds'), f.get('pl')) not in CELLS:
            continue
        if not ln.startswith('RESULT ') or f.get('seed') not in SEEDS:
            raise Fail(f'qa21 F {f.get("ds")} H{f.get("pl")} seed {f.get("seed")}: a line that is not a registered RESULT: {ln[:100]!r}')
        res[(f'{f["ds"]}:{f["pl"]}', f['seed'])].append(ln)
    for (cell, s), pin in sorted(QA21_ROWS.items()):
        ds, pl = cell.split(':')
        got = res[(cell, s)]
        if len(got) != 1:
            raise Fail(f'qa21 F {ds} H{pl} seed {s}: {len(got)} RESULT rows, want 1')
        h = hashlib.sha256(got[0].encode()).hexdigest()           # the line without its newline
        if h != pin:
            raise Fail(f'qa21 F {ds} H{pl} seed {s}: row sha256 {h} != pin {pin}')
        r = parse_line(got[0], f'qa21 F {ds} H{pl} {s}')
        ett[(cell, s)] = check_row(r, 'ett', B, cell, s, sha=QA21_RUN_SHA, where=f'stored qa21 F {ds} H{pl} {s}')
        q21log = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(QA21_ETT)))), 'log', 'flif-v1-ett-qa21orig')
        d = r.get('dir', '')
        if not (os.path.isabs(d) and os.path.normpath(d) == d and d.startswith(q21log + os.sep) and os.path.isdir(d)
                and not os.path.islink(d) and os.path.isfile(os.path.join(d, 'logargs.txt'))):
            raise Fail(f'stored qa21 F {ds} H{pl} {s}: run folder {d!r} is not a real folder with logargs.txt under {q21log}')
    return mref, ett


def la_check(new, ett_f):
    """logargs of every new run against its twin: MIT-BIH rows against the G1 run (anchored by MIT_LA), ETT rows (and G2) against the
    stored qa21 F run of the same cell and seed (the new code adds the one option neo_mtq)."""
    g1 = logargs(new[(GM, B, 'pe0', '42')]['dir'], 'G1')
    for k, v in MIT_LA.items():
        if la_value(g1, k, 'G1') != v:
            raise Fail(f'G1 logargs {k}={la_value(g1, k, "G1")!r}, want {v!r}')
    md = os.path.realpath(la_value(g1, 'root_path', 'G1'))
    for fn, h in MIT_DATA_SHA.items():
        q = os.path.join(md, fn)
        if not os.path.isfile(q) or sha256(q) != h:
            raise Fail(f'{q}: missing or sha256 != the registered MIT-BIH data hash')
    n = 0
    for key, r in new.items():
        su, c, st, s = key
        where = f'{su} {key[1:]} logargs'
        la = logargs(r['dir'], where)
        if la_value(la, 'save_result_path', where) != r['dir']:
            raise Fail(f'{where}: save_result_path is not the run folder of its RESULT row')
        if TASK[su] == 'classification':
            la_compare(la, g1, where, vary=('seed', 'neo_mtq', 'ssa_pe'))
            want = {'seed': s, 'neo_mtq': MTQ[c], 'ssa_pe': st[-1]}
        else:
            tw = logargs(ett_f[(st, s)]['dir'], where + ' (qa21 twin)')
            if la_value(tw, 'save_result_path', where) != ett_f[(st, s)]['dir']:
                raise Fail(f'{where}: the qa21 twin save_result_path is not its run folder')
            la_compare(la, tw, where, vary=('neo_mtq',), added=('neo_mtq',))
            want = {'neo_mtq': MTQ[c], 'epoch': str(ETT_EMAX), 'patience': ETT_FIX['patience'], 'val_per_epoch': '1'}
        for k, v in want.items():
            if la_value(la, k, where) != v:
                raise Fail(f'{where}: {k}={la_value(la, k, where)!r}, want {v!r}')
        n += 1
    return n


def load_new(root, sha, suites):
    want = [k for k in queue_table() if k[0] in suites]
    got, inodes = {}, set()
    for su in suites:
        p = os.path.join(root, TASK[su], 'results', su, 'raw.txt')
        if not os.path.isfile(p):
            raise Fail(f'{p}: missing')
        for r in parse(p):
            kind = 'mit' if TASK[su] == 'classification' else 'ett'
            setting = (f"pe{r.get('pe')}" if kind == 'mit' else f"{r.get('ds')}:{r.get('pl')}")
            k = (su, r.get('cond'), setting, r.get('seed'))
            if k not in want:
                raise Fail(f'{p}: unregistered row {k}')
            if k in got:
                raise Fail(f'{p}: duplicate row {k}')
            got[k] = check_row(r, kind, k[1], k[2], k[3], sha=sha, where=f'{su} {k[1:]}')
            ino = run_dir_ok(r, root, su, f'{su} {k[1:]}')
            if ino in inodes:
                raise Fail(f'{su} {k[1:]}: run folder shared with another row')
            inodes.add(ino)
    miss = [k for k in want if k not in got]
    if miss:
        raise Fail(f'missing rows {miss[:4]} ({len(miss)})')
    return got


def csv_rows(p, where, sep):
    if not (os.path.isfile(p) and os.path.realpath(p) == p):
        raise Fail(f'{where}: no real {p}')
    L = [ln.rstrip('\n') for ln in open(p) if ln.strip()]
    if len(L) < 2:
        raise Fail(f'{where}: {p} has no data row')
    head = [x.strip() for x in L[0].split(sep)]
    return [dict(zip(head, [x.strip() for x in ln.split(sep)])) for ln in L[1:]], head


def art_check(new, ett_f, mref):
    """the RESULT values that the judge reads against the run's own files (P1-3 of Codex AK), and the RESULT field list against the
    registered row format (MIT-BIH: the stored G1 row; ETT: the qa21 twin row): no extra or missing field"""
    n = 0
    rows = list(new.items()) + [((SE, B, k[0], k[1]), r) for k, r in ett_f.items()]
    for key, r in rows:
        su, c, st, s = key
        where = f'{su} {key[1:]} files'
        ref = list(mref) if TASK[su] == 'classification' else list(ett_f[(st, s)])
        if list(r) != ref:
            raise Fail(f'{where}: RESULT field list differs from the registered format: only here {sorted(set(r) - set(ref))[:4]}, '
                       f'missing {sorted(set(ref) - set(r))[:4]}')
        d = r['dir']
        if TASK[su] == 'classification':
            ep, _ = csv_rows(os.path.join(d, 'log', 'best_log_0.csv'), where, ',')
            if [e['epoch'] for e in ep] != [str(i) for i in range(30)]:
                raise Fail(f'{where}: best_log_0.csv epochs are not 0..29')
            for k in ('val_f1', 'val_tot_acc'):
                if f"{float(ep[-1][k]):.6f}" != r[k]:
                    raise Fail(f'{where}: RESULT {k} != the last epoch of best_log_0.csv')
            fr, _ = csv_rows(os.path.join(d, 'log', 'final+result.csv'), where, ',')
            if len(fr) != 1 or fr[0].get('total_fft_uJ') != r['total_fft_uJ']:
                raise Fail(f'{where}: RESULT total_fft_uJ != final+result.csv')
        else:
            be = os.path.join(d, 'log', 'best_epoch.txt')
            if not (os.path.isfile(be) and os.path.realpath(be) == be) or open(be).read().split() != r['best_epoch_val_epochs'].split(':'):
                raise Fail(f'{where}: log/best_epoch.txt != RESULT best_epoch_val_epochs')
            fr, _ = csv_rows(os.path.join(d, 'log', 'final+result.csv'), where, ',')
            b = [x for x in fr if x.get('weights') == 'best']
            if len(b) != 1 or any(b[0].get(k) != r[k] for k in ('val_loss_best', 'total_fft_uJ')):
                raise Fail(f'{where}: RESULT val_loss_best / total_fft_uJ != the best row of final+result.csv')
        n += 1
    return n


def gate_compare(new, ref, where):
    a = {k: v for k, v in new.items() if k not in FREE}
    b = {k: v for k, v in ref.items() if k not in FREE}
    if list(a) != list(b):
        raise Fail(f'{where}: field set / order differs: only new {sorted(set(a) - set(b))[:4]} only stored {sorted(set(b) - set(a))[:4]}')
    bad = [k for k in a if a[k] != b[k]]
    if bad:
        raise Fail(f'{where}: {len(bad)} fields differ: {bad[:8]} (values not printed: test columns are not read before the screen)')
    return len(a)


# ---- verdicts -----------------------------------------------------------------------------------------------------------------
def mit_verdict(pairs):
    """pairs: [(V val_f1, F val_f1)] (Decimal of the printed string), 3 seeds -> label, bar, mean %p, d list, withheld flags.
    Exact rational arithmetic (Fraction): the boundaries (+0.5, +0.1 %p) are compared without division rounding."""
    P = [(Fraction(v), Fraction(f)) for v, f in pairs]

    def lab(ds):
        m = sum(ds) / len(ds)
        up, dn = sum(d > 0 for d in ds), sum(d < 0 for d in ds)
        label = 'better' if (m >= Fraction(1, 2) and up >= 2) else 'worse' if (m <= Fraction(-1, 2) and dn >= 2) else 'no clear difference'
        bar = m >= Fraction(1, 10) and up >= 2
        return label, bar, m
    c = lambda sv, sf: [(v + sv * HALF - (f + sf * HALF)) * 100 for v, f in P]
    ds = c(0, 0)
    label, bar, m = lab(ds)
    # the label regions are monotone in every d_s (better / bar: up-sets, worse: a down-set), so the two extreme corners of the box
    # (every V low and F high; every V high and F low) decide whether anything inside it can change the label or the bar
    corners = [lab(c(-1, 1)), lab(c(1, -1))]
    wl = any(x[0] != label for x in corners)
    wb = any(x[1] != bar for x in corners)
    return dict(label=label, bar=bar, mean=m, d=ds, label_withheld=wl, bar_withheld=wb)


def ett_verdict(pairs):
    """pairs: [(V val_loss_best, F val_loss_best)], 12 pairs -> label, bar, R (fraction), r list, withheld flags (exact rationals;
    r = V / F - 1 rises with V and falls with F, so the same two corners decide)."""
    P = [(Fraction(v), Fraction(f)) for v, f in pairs]

    def lab(rs):
        R = sum(rs) / len(rs)
        dn, up = sum(r < 0 for r in rs), sum(r > 0 for r in rs)
        label = 'better' if (R <= Fraction(-1, 100) and dn >= 8) else 'worse' if (R >= Fraction(1, 100) and up >= 8) else 'no clear difference'
        bar = R <= Fraction(-1, 200) and dn >= 7
        return label, bar, R
    c = lambda sv, sf: [(v + sv * HALF) / (f + sf * HALF) - 1 for v, f in P]
    rs = c(0, 0)
    label, bar, R = lab(rs)
    corners = [lab(c(-1, 1)), lab(c(1, -1))]
    wl = any(x[0] != label for x in corners)
    wb = any(x[1] != bar for x in corners)
    return dict(label=label, bar=bar, R=R, r=rs, label_withheld=wl, bar_withheld=wb)


def energy(pairs):
    """mean of the ratios (exact); its range over the 4 corners of the rounding box (total_fft_uJ printed with 6 decimals)."""
    P = [(Fraction(v), Fraction(f)) for v, f in pairs]
    e = lambda sv, sf: sum((v + sv * HALF) / (f + sf * HALF) for v, f in P) / len(P)
    vals = [e(sv, sf) for sv in (-1, 1) for sf in (-1, 1)]
    return e(0, 0), min(vals), max(vals)


E_CAP = Fraction(3, 2)


def bar_status(x, e):
    """one setting's screen bar: 'met' (accuracy bar met in the whole rounding box and energy <= 1.5 in the whole box), 'not' (the bar
    fails in the whole box, or energy > 1.5 in the whole box), else 'withheld'; also the energy status alone."""
    _, lo, hi = e
    es = 'ok' if hi <= E_CAP else 'over' if lo > E_CAP else 'withheld'
    if es == 'over' or (not x['bar'] and not x['bar_withheld']):
        return 'not', es
    if x['bar'] and not x['bar_withheld'] and es == 'ok':
        return 'met', es
    return 'withheld', es


def screen(v):
    """v: {'mit pe0': mit verdict, 'mit pe1': ..., 'ett': ett verdict, 'E mit pe0': (e, lo, hi), ...} -> (pass / stop / withheld,
    reason, {setting: (bar status, energy status)}). Order (registered): a withheld label -> withheld; a worse label -> stop; one bar
    met -> pass (even if another bar is withheld); a withheld bar -> withheld; else stop."""
    keys = ('mit pe0', 'mit pe1', 'ett')
    st = {k: bar_status(v[k], v['E ' + k]) for k in keys}
    if any(v[k]['label_withheld'] for k in keys):
        return 'withheld', 'a label is withheld: ' + ', '.join(k for k in keys if v[k]['label_withheld']), st
    if any(v[k]['label'] == 'worse' for k in keys):
        return 'stop', 'a label is worse: ' + ', '.join(k for k in keys if v[k]['label'] == 'worse'), st
    met = [k for k in keys if st[k][0] == 'met']
    wh = [k for k in keys if st[k][0] == 'withheld']
    if met:
        return 'pass', 'bar met with energy <= 1.5: ' + ', '.join(met), st
    if wh:
        return 'withheld', 'bar withheld: ' + ', '.join(wh), st
    return 'stop', 'no bar met (with energy <= 1.5)', st


# ---- main ---------------------------------------------------------------------------------------------------------------------
def judge(root, sha):
    mref, ett_f = stored(root)
    new = load_new(root, sha, (GM, GE, SV, SVB, SE))
    out = {'gates': {}, 'variants': {}}
    out['gates']['G1 MIT-BIH F VAL=1 seed 42'] = gate_compare(new[(GM, B, 'pe0', '42')], mref, 'G1')
    out['gates']['G2 ETTh1 H96 F seed 42 rule (b)'] = gate_compare(new[(GE, B, 'ETTh1:96', '42')], ett_f[('ETTh1:96', '42')], 'G2')
    out['logargs_checked'] = la_check(new, ett_f)
    out['files_checked'] = art_check(new, ett_f, mref)
    mit_f = {('pe0', '42'): new[(GM, B, 'pe0', '42')]}
    for pe, su in (('pe0', SV), ('pe1', SVB)):
        for s in SEEDS:
            if (pe, s) not in mit_f:
                mit_f[(pe, s)] = new[(su, B, pe, s)]
    for c in MQ:
        v = {}
        for pe, su in (('pe0', SV), ('pe1', SVB)):
            pr = [(dec(new[(su, c, pe, s)]['val_f1'], 'v'), dec(mit_f[(pe, s)]['val_f1'], 'f')) for s in SEEDS]
            v[f'mit {pe}'] = mit_verdict(pr)
            v[f'E mit {pe}'] = energy([(dec(new[(su, c, pe, s)]['total_fft_uJ'], 'e'), dec(mit_f[(pe, s)]['total_fft_uJ'], 'e')) for s in SEEDS])
        keys = [(f'{ds}:{pl}', s) for ds, pl in CELLS for s in SEEDS]
        v['ett'] = ett_verdict([(dec(new[(SE, c) + k]['val_loss_best'], 'v'), dec(ett_f[k]['val_loss_best'], 'f')) for k in keys])
        v['E ett'] = energy([(dec(new[(SE, c) + k]['total_fft_uJ'], 'e'), dec(ett_f[k]['total_fft_uJ'], 'e')) for k in keys])
        v['screen'] = screen(v)
        out['variants'][c] = v
    return out, new, mref, ett_f, mit_f


def fmt(x, n=3):
    return f'{float(x):+.{n}f}'


def jn(x):
    """JSON form of a judged number: exact rational string and a 12-digit decimal."""
    if isinstance(x, Fraction):
        return {'exact': str(x), 'approx': f'{float(x):.12g}'}
    if isinstance(x, (list, tuple)):
        return [jn(z) for z in x]
    return x


def write(out, new, ett_f, mit_f, od, sha):
    os.makedirs(od, exist_ok=True)
    L = [f'# qa22 / E24 multi-timescale query screen -- judge output, sha {sha}', '',
         'Accuracy readings are validation only (MIT-BIH val_f1, ETT val_loss_best); the energy condition uses the registered '
         'syops estimate total_fft_uJ, measured on the test inputs (ETT: the best-validation checkpoint). The gates compare every '
         'RESULT field (test columns included) by string; this summary prints no test column. Arithmetic: exact rationals of the '
         'printed 6-decimal strings.', '', '## Checks', '']
    for k, n in out['gates'].items():
        L.append(f'- {k}: PASS ({n} fields equal; time_s / sha / dir free)')
    L.append(f"- logargs: {out['logargs_checked']} runs equal to their twin runs but paths / date and the varied option")
    L.append(f"- run files: {out['files_checked']} rows (new + 12 stored qa21 F) match their own csv / epoch files and the registered field list")
    L += ['', '## Verdicts', '', 'bar = the accuracy bar; energy ok / over / withheld = E <= 1.5 in the whole rounding box / > 1.5 in the whole '
          'box / across 1.5; screen bar = met only if both hold.', '',
          '| variant | MIT-BIH bias off | MIT-BIH bias on | ETT (12 pairs) | screen |', '|---|---|---|---|---|']
    for c, v in out['variants'].items():
        cell = []
        st = v['screen'][2]
        for k in ('mit pe0', 'mit pe1'):
            x = v[k]; e = v['E ' + k]
            cell.append(f"{x['label']}{' (withheld)' if x['label_withheld'] else ''}; mean {fmt(x['mean'])} %p; seeds "
                        f"{' / '.join(fmt(d) for d in x['d'])}; bar {'met' if x['bar'] else 'not met'}{' (withheld)' if x['bar_withheld'] else ''}; "
                        f"energy {float(e[0]):.3f}x ({st[k][1]}); screen bar {st[k][0]}")
        x = v['ett']; e = v['E ett']
        cell.append(f"{x['label']}{' (withheld)' if x['label_withheld'] else ''}; R {float(x['R']) * 100:+.2f} %; lower in "
                    f"{sum(r < 0 for r in x['r'])} / 12; bar {'met' if x['bar'] else 'not met'}{' (withheld)' if x['bar_withheld'] else ''}; "
                    f"energy {float(e[0]):.3f}x ({st['ett'][1]}); screen bar {st['ett'][0]}")
        L.append(f"| {NAME[c]} | {cell[0]} | {cell[1]} | {cell[2]} | {v['screen'][0]} ({v['screen'][1]}) |")
    L += ['', '## ETT per dataset / horizon (report only, no verdict): mean r over 3 seeds, pairs lower', '',
          '| variant | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' |', '|---' * (len(CELLS) + 1) + '|']
    for c, v in out['variants'].items():
        r = v['ett']['r']
        L.append(f'| {NAME[c]} | ' + ' | '.join(f"{float(sum(r[3 * i:3 * i + 3]) / 3) * 100:+.2f} %, {sum(z < 0 for z in r[3 * i:3 * i + 3])} / 3"
                                                 for i in range(len(CELLS))) + ' |')
    L += ['', '## MIT-BIH validation macro-F1 (last epoch), seeds 42 / 7 / 2026', '', '| bias | F | MQ-m | MQ-s |', '|---|---|---|---|']
    for pe, su in (('pe0', SV), ('pe1', SVB)):
        row = [' / '.join(mit_f[(pe, s)]['val_f1'] for s in SEEDS)]
        for c in MQ:
            row.append(' / '.join(new[(su, c, pe, s)]['val_f1'] for s in SEEDS))
        L.append(f"| {'off' if pe == 'pe0' else 'on'} | " + ' | '.join(row) + ' |')
    L += ['', '## ETT best validation L1, seeds 42 / 7 / 2026 (F = stored qa21 rows)', '', '| cell | F | MQ-m | MQ-s |', '|---|---|---|---|']
    for ds, pl in CELLS:
        k = f'{ds}:{pl}'
        row = [' / '.join(ett_f[(k, s)]['val_loss_best'] for s in SEEDS)] + [' / '.join(new[(SE, c, k, s)]['val_loss_best'] for s in SEEDS) for c in MQ]
        L.append(f'| {ds} H{pl} | ' + ' | '.join(row) + ' |')
    L += ['', '## Report only (no verdict): best epoch : best val : epochs run (ETT), rho_neo, time_s', '']
    for ds, pl in CELLS:
        k = f'{ds}:{pl}'
        for c in (B,) + MQ:
            rs = [ett_f[(k, s)] if c == B else new[(SE, c, k, s)] for s in SEEDS]
            L.append(f"- {ds} H{pl} {NAME[c]}: " + '; '.join(f"{r['best_epoch_val_epochs']} rho_neo {r['rho_neo']} {r['time_s']} s" for r in rs))
    for pe, su in (('pe0', SV), ('pe1', SVB)):
        for c in (B,) + MQ:
            rs = [mit_f[(pe, s)] if c == B else new[(su, c, pe, s)] for s in SEEDS]
            L.append(f"- MIT-BIH {pe} {NAME[c]}: " + '; '.join(f"rho_neo {r['rho_neo']} firing {r['firing_rate']} {r['time_s']} s" for r in rs))
    open(os.path.join(od, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    js = {'sha': sha, 'gates': out['gates'], 'logargs_checked': out['logargs_checked'], 'files_checked': out['files_checked'], 'variants': {}}
    for c, v in out['variants'].items():
        js['variants'][NAME[c]] = {k: ({kk: jn(vv) for kk, vv in x.items()} if isinstance(x, dict) else jn(x))
                                   for k, x in v.items() if k != 'screen'}
        js['variants'][NAME[c]]['screen'] = {'status': v['screen'][0], 'reason': v['screen'][1],
                                             'settings': {k: {'bar': a, 'energy': e} for k, (a, e) in v['screen'][2].items()}}
    json.dump(js, open(os.path.join(od, 'decision.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', required=True)
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    try:
        if a.precheck:
            mref, ett = stored(root)
            print(f'PRECHECK PASS: MIT gate row (pinned file) + {len(ett)} stored qa21 F rows (pinned rows)')
            return 0
        if a.gate_only:
            mref, ett = stored(root)
            new = load_new(root, a.sha, (GM, GE))
            n1 = gate_compare(new[(GM, B, 'pe0', '42')], mref, 'G1')
            n2 = gate_compare(new[(GE, B, 'ETTh1:96', '42')], ett[('ETTh1:96', '42')], 'G2')
            nl = la_check(new, ett)
            nf = art_check(new, {k: v for k, v in ett.items() if k == ('ETTh1:96', '42')}, mref)
            print(f'GATE PASS: G1 {n1} fields, G2 {n2} fields, logargs of {nl} gate runs = their anchors / twins, files of {nf} rows')
            return 0
        out, new, mref, ett_f, mit_f = judge(root, a.sha)
        od = a.out or os.path.join(root, 'forecasting', 'results', 'flif-v1-qa22')
        write(out, new, ett_f, mit_f, od, a.sha)
        for c, v in out['variants'].items():
            print(f"{NAME[c]}: screen {v['screen'][0]} ({v['screen'][1]})")
        print(f'written {od}')
        return 0
    except Fail as e:
        print(f'FAIL: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
