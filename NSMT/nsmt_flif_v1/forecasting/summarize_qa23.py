"""MODI 2026-12-22 (qa23 / E25; user request 12-21 item 2 "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부
task에 대해서 진행해보자"; pre-registered in docs/MODI_PROJECT_LOG.md): judge of the validation-stage screen "stored recipe + SWA"
(classification/swa_posthoc.py, a pretrained-AdamW SWA variant from Algorithm 1 of the paper) for two models, each against its own
stored weights:

  F   rd_pop_lif_memd  pop LIF (na), the memd query       Spikformer(DE)  spkall_lif  the attention-only spiking baseline

Read. Accuracy: validation only. The SWA rows carry no test column (the test passes are written to <run>/sealed/ and never read
here); energy = total_fft_uJ (synapse + neuron estimate on the test inputs, the same code for every arm).
  MIT-BIH  vf1_<arm> = macro-F1 on the VAL=1 fold (relative position bias off), 3 seeds; A0 = the stored last-epoch weights
  ETT      vmae_<arm> = element-wise validation MAE (all windows, steps, channels; independent of the shuffled loader's batch order),
           ETTh1 / ETTm1 x H96 / H720 x 3 seeds = 12 pairs; A0 = the stored best-validation checkpoint (rule (b))
  arms     A0 (stored BN), A0BN (BN recomputed), LAST (w_K, running BN), LASTBN (w_K, BN recomputed), SWA (the mean, BN recomputed)

Registered rules (two verdicts always; the printed 6-decimal strings; exact rationals; the verdict functions of summarize_qa22.py):
  MIT-BIH  d_s = 100 (vf1_SWA - vf1_A0) %p: better mean >= +0.5 and >= 2 / 3 seeds d > 0; worse mean <= -0.5 and >= 2 / 3 d < 0;
           bar mean >= +0.1 and >= 2 / 3 d > 0
  ETT      r = vmae_SWA / vmae_A0 - 1 over 12 pairs, R = mean r: better R <= -1 % and >= 8 / 12 r < 0; worse R >= +1 % and >= 8 / 12
           r > 0; bar R <= -0.5 % and >= 7 / 12 r < 0
  energy   E = mean of fft_SWA / fft_A0; ok = E <= 1.5 in the whole rounding box, over = E > 1.5 in the whole box, else withheld
  rounding every printed value v stands for [v - 5e-7, v + 5e-7]; a label / bar that changes in the box is withheld
  screen   per model over the settings 'mit' and 'ett', in this order: a withheld label -> withheld; a worse label -> stop; a setting
           with its bar met and energy ok (whole box) -> pass; a withheld bar (or withheld energy with the bar met) -> withheld;
           else stop. F pass -> a test-stage confirmation registered separately (SWA then applied to every compared model).
  report   (no verdict) the decomposition SWA - A0 = (SWA - LASTBN) [averaging] + (LASTBN - A0BN) [restart + extra training] +
           (A0BN - A0) [BN recomputation] (ETT: each over vmae_A0); the interaction d_F - d_SF (MIT-BIH) / r_F - r_SF (ETT); b, N, K,
           steps, weight movement, BN batches, firing rates
Fail-closed (exit 1, no verdict, distinct from 'withheld'): a SKIP / STOP line, a missing / duplicate / extra row, a source line
sha256 that is not its pin (ETT and MIT-BIH F: SRC_PINS / S3F_PINS here and the committed manifest qa23_sources.json; MIT-BIH
Spikformer(DE): qa23_pins_s3.json of the S3 pin tag), a field list that is not the registered one, a fixed field that differs,
b / N that are not the source's (manifest), K != ceil(B / 4), n_models != K + 1, steps != K x bn_batches, bn_batches != the
registered loader batch count, a judged value not printed with 6 decimals, not finite or out of range (F1 in (0, 1], MAE and energy
> 1e-6; a denominator must exceed the rounding half-width), rho / move / hash fields of the wrong form (rho_neo = None only for
Spikformer(DE)), gate != PASS, a run sha != its part's sha (ETT rows: --sha = the pre-registration tag; MIT-BIH rows: --sha3 = the
S3 pin tag, default --sha), a run folder that is not its registered path or has a link, two rows sharing a run folder / json (path
or inode), a swa_result.json that differs from its RESULT row or from the manifest (task / cond / seed / ds / pl, source folder,
raw file, every source hash, swa_frac / swa_lr_frac, every group lr = base x 0.1 with base = the source lr, the validation gate
pair = the A0 value, the test / energy gate = 33 (MIT-BIH) / 20 (ETT) fields, BN batches of every arm, non-finite numbers).
Codex audit AQ P1-3 / P1-5 / P2-5.
usage (forecasting/): python summarize_qa23.py --precheck s2|s3 | --pin mit <cond> <seed> | --pin ett <cond> <seed> <ds> <pl>
       | --build-sources prereg|s3sf --out <json> [--s1raw <raw>] | --check-only mit|ett --sha <s> [--sha3 <s3>]
       | --sha <s> [--sha3 <s3>] [--root <nsmt_flif_v1>] [--out d]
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
sys.path.insert(0, HERE)
import summarize_qa22 as Q                                    # noqa: E402  (the registered verdict functions, unchanged)

TAG = 'exp/nsmt-flif-neo-20261222-qa23-prereg'
F, SF = 'rd_pop_lif_memd', 'spkall_lif'
NAME = {F: 'F', SF: 'Spikformer(DE)'}
SEEDS = ('42', '7', '2026')
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
ARMS = ('A0', 'A0BN', 'LAST', 'LASTBN', 'SWA')
RAW = {'mit': 'classification/results/flif-v1-mitbih-qa23swa/raw.txt', 'ett': 'forecasting/results/flif-v1-ett-qa23swa/raw.txt'}
RUNS = {'mit': 'classification/log/flif-v1-mitbih-qa23swa', 'ett': 'forecasting/log/flif-v1-ett-qa23swa'}
S1RAW = 'classification/results/flif-v1-mitbih-qa23sf/raw.txt'          # S1 (relative to the run worktree's nsmt_flif_v1)
W = '/dev/shm/claude_scratch_29521dc8'
QA21_ETT = W + '/wt-qa21/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-qa21orig/raw.txt'
Q22G = W + '/wt-qa22/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa22-repro/raw.txt'
Q22V = W + '/wt-qa22/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa22v/raw.txt'
SOURCES = os.path.join(HERE, 'qa23_sources.json')     # committed with the pre-registration: 24 ETT + 3 MIT-BIH F sources
S3_PINS = os.path.join(HERE, 'qa23_pins_s3.json')     # committed with the S3 pin tag: the 3 MIT-BIH Spikformer(DE) sources (S1)
SRC_FILES = {'mit': ('model_state/config.pt', 'model_state/best+model.pt', 'log/best_log_0.csv', 'log/final+result.csv'),
             'ett': ('model_state/config.pt', 'model_state/checkpoint.pth', 'log/best_log_0.csv', 'log/final+result.csv')}
ENTRY = {'raw', 'line_sha', 'dir', 'files', 'cfg_core', 'b', 'N'}
BN_BATCHES = {'mit': 120, ('ETTh1', '96'): 133, ('ETTh1', '720'): 123, ('ETTm1', '96'): 538, ('ETTm1', '720'): 528}
TEST_FIELDS = {'mit': 33, 'ett': 20}                  # columns of final+result.csv compared by the A0 test / energy gate
BASE_LR = {'mit': 0.01, 'ETTh1': 0.0005, 'ETTm1': 0.001}
HEX = re.compile(r'[0-9a-f]{64}')
SCI = re.compile(r'\d\.\d{6}e[+-]\d{2}')
# the 24 ETT source rows of qa21 (rule (b), sha d717b462c): sha256 of each RESULT line without its newline, pinned 2026-12-22 KST
SRC_PINS = {
    ('rd_pop_lif_memd', 'ETTh1', '720', '2026'): 'e6485a738aaabfd55102f07f834991e087a9142ac510599ba3c38a95f6ef7a49',
    ('rd_pop_lif_memd', 'ETTh1', '720', '42'): 'ed7cc2dcaf24a2624ef90b1668480ceeca775e00fb18401dd8b402c20baaa9ea',
    ('rd_pop_lif_memd', 'ETTh1', '720', '7'): 'afe154139574bbd3c61815159df088ee1cc570cdfdb207b1d59fd8a9c340f9a6',
    ('rd_pop_lif_memd', 'ETTh1', '96', '2026'): 'f246f15899f66f47602f6c43e9a80b5708f208c509e3906174efce6b23c492fc',
    ('rd_pop_lif_memd', 'ETTh1', '96', '42'): '256cab577155a22f8e8099e810bdaf357bb93322a8dd3ae0e17c4434fab9054f',
    ('rd_pop_lif_memd', 'ETTh1', '96', '7'): 'a81fa2098b50b1d6bc6d18bbd5de5c3d64ec6c44f7d1ba47085c365cc80e107c',
    ('rd_pop_lif_memd', 'ETTm1', '720', '2026'): '9ae583213f6e14c2d2d539b083c37fe755dc152c37958387835acba9c4f75651',
    ('rd_pop_lif_memd', 'ETTm1', '720', '42'): '285a2d479588bab65395cba6743a2f686b5461aec1210acfff2c7cb0fec3fff5',
    ('rd_pop_lif_memd', 'ETTm1', '720', '7'): 'c9f9e6d2c2757636d7802cd1300f5f06ae3f5122b3523b73638aa4023f113de4',
    ('rd_pop_lif_memd', 'ETTm1', '96', '2026'): '5c4af74bdde771d25ae572c294012b9b7e853c08c7a9390e8581c529aae9b6dc',
    ('rd_pop_lif_memd', 'ETTm1', '96', '42'): '60369343c72ea0d16e159761d6d0d2a0785ed35eec35f6bf60106b506cd3a515',
    ('rd_pop_lif_memd', 'ETTm1', '96', '7'): '6eeb002183d4289c200e20f7d8efda7b7960afe3de3b36a0912c8d8c614bea0c',
    ('spkall_lif', 'ETTh1', '720', '2026'): '2cabeea3fd98d7ccbb3ef195cbba96cb091d89057e953985d33ddf461ecae420',
    ('spkall_lif', 'ETTh1', '720', '42'): '7ddf3ce498849bc1884d29d5d40a855ad31de9c3f5ea0bdc11f24118c46ba554',
    ('spkall_lif', 'ETTh1', '720', '7'): '86facf15a002b181f95f25f54695f6151f6dbfb8f43a53209f932804145c1b18',
    ('spkall_lif', 'ETTh1', '96', '2026'): '4f5ea890fedd00bc39e8138d60d4f2cb931133ba7a0f40f5389ea53c8435e8bf',
    ('spkall_lif', 'ETTh1', '96', '42'): 'd1da4333166a9c080e7eb5c2f762708256e91e1d7262f74199c7a18e6b78a55c',
    ('spkall_lif', 'ETTh1', '96', '7'): 'bf7f6190fde03c0b32892992df5bba5bfc714a682fc3f482c9184a3e7ee63783',
    ('spkall_lif', 'ETTm1', '720', '2026'): '97af6ece405ad35a4ccc4197aa80f1954aed3f8aa6630f5d41cca35803f0dfa3',
    ('spkall_lif', 'ETTm1', '720', '42'): '3b0196b1086f86b65fa8849a917b7b57d26bb4ad30c87ff77eb928219ad77139',
    ('spkall_lif', 'ETTm1', '720', '7'): 'fc9d84e9db55c00ffc20346326aa778cc5e220d30fc6413a9a250c1e10c0edca',
    ('spkall_lif', 'ETTm1', '96', '2026'): 'd7dd309735aaadcfc384f9bec73a129dd8e2d509e09e1ad219fc6b588a5d4593',
    ('spkall_lif', 'ETTm1', '96', '42'): '35ffc15a6bd32c87e92b0148bcdb200610931cba20e2ce7d3e88068e129c69f0',
    ('spkall_lif', 'ETTm1', '96', '7'): 'c9c62fd4745610fed150df6dfe8ae3e6cbba015fc64cf6aa2082180cf1787853',
}
# the 3 MIT-BIH F source rows (qa22 G1 seed 42 = flif-v1-mitbih-qa22-repro, qa22v seeds 7 / 2026; VAL=1, bias off): sha256 of each
# RESULT line without its newline, pinned 2026-12-22 KST
S3F_PINS = {
    (F, None, None, '42'): 'f39bd0953edc709f503d56a86afe75ddd8d0cd0a1c4cb2cc11344902327e2a3e',
    (F, None, None, '7'): '7d369a07195a28d122c23a0bf99673cc07cc8048fca6cbfbe60d476eaaac9757',
    (F, None, None, '2026'): '6b4571674af2222f5e31985deab61b0eafbbc1c287dcbb76f9cc39aff1b01d18',
}
VK = {'mit': 'vf1', 'ett': 'vmae'}
Fail = Q.Fail
SIX = Q.SIX


def fields_for(task):
    """the registered RESULT field list of swa_posthoc.py, in order."""
    f = ['exp', 'task', 'cond', 'seed'] + (['ds', 'pl'] if task == 'ett' else [])
    f += ['b', 'N', 'B', 'K', 'n_models', 'steps', 'lr_frac', 'swa_frac']
    f += [f'{VK[task]}_{a}' for a in ARMS] + [f'fft_{a}' for a in ARMS]
    f += ['rho_neo_A0', 'rho_neo_SWA', 'rho_hippo_A0', 'rho_hippo_SWA', 'move_last', 'move_swa', 'bn_batches',
          'gate', 'src_line_sha', 'w_sha', 'time_s', 'sha', 'dir']
    return f


def keys(task):
    if task == 'mit':
        return [(c, None, None, s) for c in (F, SF) for s in SEEDS]
    return [(c, ds, pl, s) for c in (F, SF) for ds, pl in CELLS for s in SEEDS]


def mkey(task, k):
    c, ds, pl, s = k
    return f'{task}|{c}|{s}' + (f'|{ds}|{pl}' if task == 'ett' else '')


def where_of(task, k):
    return f'{task} {NAME[k[0]]} {k[1] or ""}{":" + k[2] if k[2] else ""} seed {k[3]}'


def strict_json(p):
    def bad(c):
        raise Fail(f'{p}: non-finite constant {c}')
    with open(p) as f:
        return json.load(f, parse_constant=bad)


def entry_ok(task, k, e, where):
    """the schema of one manifest entry."""
    if not isinstance(e, dict) or set(e) != ENTRY:
        raise Fail(f'{where}: manifest entry keys {sorted(e) if isinstance(e, dict) else e!r} != {sorted(ENTRY)}')
    if not (HEX.fullmatch(str(e['line_sha'])) and HEX.fullmatch(str(e['cfg_core']))):
        raise Fail(f'{where}: manifest line_sha / cfg_core is not a sha256')
    if not isinstance(e['files'], dict) or set(e['files']) != set(SRC_FILES[task]) or \
            not all(HEX.fullmatch(str(v)) for v in e['files'].values()):
        raise Fail(f'{where}: manifest files are not the registered {len(SRC_FILES[task])} sha256 values')
    if not (isinstance(e['b'], int) and isinstance(e['N'], int)) or isinstance(e['b'], bool):
        raise Fail(f'{where}: manifest b / N are not whole numbers')
    if task == 'mit' and (e['b'], e['N']) != (29, 30) or task == 'ett' and not (0 <= e['b'] < e['N'] == min(e['b'] + 4, 50)):
        raise Fail(f'{where}: manifest b / N {e["b"]} / {e["N"]} are not the registered recipe')
    if not (os.path.isabs(e['raw']) and os.path.isabs(e['dir'])):
        raise Fail(f'{where}: manifest raw / dir are not absolute paths')
    want_raw = QA21_ETT if task == 'ett' else (Q22G if k[3] == '42' else Q22V) if k[0] == F else None
    if want_raw and e['raw'] != want_raw:
        raise Fail(f'{where}: manifest raw is not the registered source file')
    want_pin = SRC_PINS.get(k) if task == 'ett' else S3F_PINS.get(k)
    if want_pin and e['line_sha'] != want_pin:
        raise Fail(f'{where}: manifest line_sha differs from the pin in this file')
    return e


def manifest(task):
    """{judge key: entry}: ETT and MIT-BIH F from SOURCES, MIT-BIH Spikformer(DE) from S3_PINS (Codex AQ P1-1)."""
    if not os.path.isfile(SOURCES):
        raise Fail(f'{SOURCES}: missing')
    m = strict_json(SOURCES)
    want = {mkey('ett', k) for k in keys('ett')} | {mkey('mit', k) for k in keys('mit') if k[0] == F}
    if set(m) != want:
        raise Fail(f'{os.path.basename(SOURCES)}: keys are not the registered 27 (extra {sorted(set(m) - want)[:3]}, '
                   f'missing {sorted(want - set(m))[:3]})')
    out = {}
    for k in keys(task):
        if task == 'mit' and k[0] == SF:
            continue
        out[k] = entry_ok(task, k, m[mkey(task, k)], f'{os.path.basename(SOURCES)} {mkey(task, k)}')
    if task == 'mit':
        if not os.path.isfile(S3_PINS):
            raise Fail(f'{S3_PINS}: missing (the S1 source rows are pinned by a dated entry before S3 starts)')
        s3 = strict_json(S3_PINS)
        w3 = {mkey('mit', k) for k in keys('mit') if k[0] == SF}
        if set(s3) != w3:
            raise Fail(f'{os.path.basename(S3_PINS)}: keys {sorted(s3)} != {sorted(w3)}')
        for k in keys('mit'):
            if k[0] == SF:
                out[k] = entry_ok('mit', k, s3[mkey('mit', k)], f'{os.path.basename(S3_PINS)} {mkey("mit", k)}')
    return out


def pins(task):
    return {k: e['line_sha'] for k, e in manifest(task).items()}


def num(v, where, k, lo=None, hi=None, lo_open=True):
    if not SIX.fullmatch(v):
        raise Fail(f'{where}: {k}={v!r} not printed with 6 decimals')
    x = Q.dec(v, f'{where} {k}')
    if lo is not None and (x <= lo if lo_open else x < lo) or hi is not None and x > hi:
        raise Fail(f'{where}: {k}={v} out of the registered range')
    return x


def check_row(r, task, key, ent, sha, where, root=None):
    c, ds, pl, s = key
    want = fields_for(task)
    if list(r) != want:
        raise Fail(f'{where}: field list differs: only row {sorted(set(r) - set(want))[:4]} only registered {sorted(set(want) - set(r))[:4]}')
    fix = {'exp': 'nsmt_flif_v1_swa', 'task': task, 'cond': c, 'seed': s, 'lr_frac': '0.1', 'swa_frac': '0.25', 'gate': 'PASS'}
    if task == 'ett':
        fix.update(ds=ds, pl=pl)
    for k, v in fix.items():
        if r[k] != v:
            raise Fail(f'{where}: {k}={r[k]!r}, want {v!r}')
    if r['src_line_sha'] != ent['line_sha']:
        raise Fail(f'{where}: source line sha256 is not its pin')
    if not HEX.fullmatch(r['w_sha']) or r['w_sha'] != ent['files'][SRC_FILES[task][1]]:
        raise Fail(f'{where}: w_sha is not the manifest weight sha256')
    if r['sha'] != sha:
        raise Fail(f'{where}: sha {r["sha"]} != {sha}')
    ints = {}
    for k in ('b', 'N', 'B', 'K', 'n_models', 'steps', 'bn_batches', 'time_s'):
        if not re.fullmatch(r'0|[1-9]\d*', r[k]):
            raise Fail(f'{where}: {k}={r[k]!r} is not a whole number')
        ints[k] = int(r[k])
    b, N, B, K = ints['b'], ints['N'], ints['B'], ints['K']
    if (b, N) != (ent['b'], ent['N']) or B != N or not 0 <= b < N <= 50:
        raise Fail(f'{where}: b / N / B {b} / {N} / {B} are not the source run (manifest {ent["b"]} / {ent["N"]})')
    if task == 'ett' and N != min(b + 4, 50):
        raise Fail(f'{where}: rule (b) N {N} != min(b + 4, 50)')
    nb = BN_BATCHES['mit' if task == 'mit' else (ds, pl)]
    if K != -(-B // 4) or ints['n_models'] != K + 1:
        raise Fail(f'{where}: K {K} != ceil({B} / 4) or n_models != K + 1')
    if ints['bn_batches'] != nb or ints['steps'] != K * nb:
        raise Fail(f'{where}: bn_batches {ints["bn_batches"]} != {nb} or steps {ints["steps"]} != K x {nb}')
    for a in ARMS:
        if task == 'mit':
            num(r[f'vf1_{a}'], where, f'vf1_{a}', lo=Fraction(1, 10 ** 6), hi=1)
        else:
            num(r[f'vmae_{a}'], where, f'vmae_{a}', lo=Fraction(1, 10 ** 6), hi=1000)
        num(r[f'fft_{a}'], where, f'fft_{a}', lo=Fraction(1, 10 ** 6))
    for k in ('rho_neo_A0', 'rho_neo_SWA', 'rho_hippo_A0', 'rho_hippo_SWA'):
        if r[k] == 'None' and k.startswith('rho_neo') and c == SF:
            continue
        if not re.fullmatch(r'\d+\.\d+', r[k]) or not 0 <= Decimal(r[k]) <= 1:
            raise Fail(f'{where}: {k}={r[k]!r} is not a rate in [0, 1]' + (' (None only for Spikformer(DE) rho_neo)' if r[k] == 'None' else ''))
    for k in ('move_last', 'move_swa'):
        if not SCI.fullmatch(r[k]) or not Decimal(r[k]) > 0:
            raise Fail(f'{where}: {k}={r[k]!r} is not a positive number in the printed form')
    if root is not None:
        want_dir = os.path.join(os.path.abspath(root), RUNS[task], *( [ds, f'p{pl}'] if task == 'ett' else []), f'{c}_seed{s}')
        if r['dir'] != want_dir:
            raise Fail(f'{where}: run folder is not the registered path')
    return ints


def art_check(r, task, key, ent, where, seen):
    """swa_result.json against its RESULT row and the manifest; folders / json files unique by path and inode (Codex AQ P1-3)."""
    c, ds, pl, s = key
    d = os.path.abspath(r['dir'])
    p = os.path.join(d, 'log', 'swa_result.json')
    if os.path.realpath(d) != d or os.path.realpath(p) != p:
        raise Fail(f'{where}: a link in the run folder path')
    if not os.path.isfile(p):
        raise Fail(f'{where}: {p} missing')
    for tag, x in (('folder', d), ('json', p)):
        st = os.stat(x)
        for u in ((tag, x), (tag, st.st_dev, st.st_ino)):
            if u in seen:
                raise Fail(f'{where}: the run {tag} is shared with another row')
            seen.add(u)
    j = strict_json(p)
    vk = 'f1' if task == 'mit' else 'mae'
    ident = {'task': task, 'cond': c, 'seed': int(s), 'ds': ds, 'pl': int(pl) if pl else None, 'key': mkey(task, key),
             'source_dir': ent['dir'], 'source_raw': ent['raw'], 'source_cfg_core': ent['cfg_core'],
             'source_hash': {**ent['files'], 'raw_line': ent['line_sha']}, 'swa_frac': 0.25, 'swa_lr_frac': 0.1}
    bad = [k for k, v in ident.items() if j.get(k) != v]
    if bad:
        raise Fail(f'{where}: swa_result.json differs from the row / manifest in {bad}')
    for k in ('b', 'N', 'B', 'K', 'n_models', 'steps'):
        if str(j.get(k)) != r[k]:
            raise Fail(f'{where}: swa_result.json {k}={j.get(k)} != RESULT {r[k]}')
    for a in ARMS:
        if f"{j['arms'][a]['val'][vk]:.6f}" != r[f'{VK[task]}_{a}'] or j['arms'][a]['energy']['total_fft_uJ'] != r[f'fft_{a}']:
            raise Fail(f'{where}: swa_result.json arm {a} differs from the RESULT row')
    g = j.get('gate', {})
    if not (isinstance(g.get('val'), list) and len(g['val']) == 2 and g['val'][0] == g['val'][1] == r[f'{VK[task]}_A0']):
        raise Fail(f'{where}: the validation gate pair is not the A0 value twice')
    if g.get('test_row_fields_equal') != TEST_FIELDS[task]:
        raise Fail(f'{where}: the A0 test / energy gate compared {g.get("test_row_fields_equal")} fields (want {TEST_FIELDS[task]})')
    base = BASE_LR['mit' if task == 'mit' else ds]
    gr = j.get('groups')
    if not gr or any(x.get('base_lr') != base or x.get('lr') != base * 0.1 or x.get('steps') != int(r['steps']) for x in gr):
        raise Fail(f'{where}: a parameter group lr is not base {base} x 0.1 or its steps differ')
    bn = j.get('bn', {})
    nb = int(r['bn_batches'])
    if set(bn) != {'LASTBN', 'SWA', 'A0BN'} or any((v['batches'], v['min_seen'], v['max_seen']) != (nb, nb, nb) for v in bn.values()):
        raise Fail(f'{where}: BatchNorm recomputation counts are not {nb} batches for every arm')
    return j


def load(root, task, sha, check_art=True):
    p = os.path.join(root, RAW[task])
    if not os.path.isfile(p):
        raise Fail(f'{p}: missing')
    for ln in open(p):
        if 'SWA STOP' in ln:
            raise Fail(f'{p}: a STOP line')
    rows = Q.parse(p)                                         # a SKIP line fails
    man = manifest(task)
    got = {}
    for r in rows:
        k = (r.get('cond'), r.get('ds'), r.get('pl'), r.get('seed'))
        if k not in man:
            raise Fail(f'{p}: unexpected row {k}')
        if k in got:
            raise Fail(f'{p}: duplicate row {k}')
        got[k] = r
    miss = [k for k in man if k not in got]
    if miss:
        raise Fail(f'{p}: missing rows {miss[:4]}')
    out, seen = {}, set()
    for k in keys(task):
        where = where_of(task, k)
        ints = check_row(got[k], task, k, man[k], sha, where, root if check_art else None)
        j = art_check(got[k], task, k, man[k], where, seen) if check_art else None
        out[k] = (got[k], ints, j)
    return out


def screen2(v):
    """v: {'mit': verdict, 'ett': verdict, 'E mit': energy, 'E ett': energy} -> (pass / stop / withheld, reason, status)."""
    ks = ('mit', 'ett')
    st = {k: Q.bar_status(v[k], v['E ' + k]) for k in ks}
    if any(v[k]['label_withheld'] for k in ks):
        return 'withheld', 'a label is withheld: ' + ', '.join(k for k in ks if v[k]['label_withheld']), st
    if any(v[k]['label'] == 'worse' for k in ks):
        return 'stop', 'a label is worse: ' + ', '.join(k for k in ks if v[k]['label'] == 'worse'), st
    met = [k for k in ks if st[k][0] == 'met']
    wh = [k for k in ks if st[k][0] == 'withheld']
    if met:
        return 'pass', 'bar met with energy <= 1.5: ' + ', '.join(met), st
    if wh:
        return 'withheld', 'bar withheld: ' + ', '.join(wh), st
    return 'stop', 'no bar met (with energy <= 1.5)', st


def common_den(rows, task, hi, lo):
    """report only: per pair (X_hi - X_lo) (MIT-BIH: 100 x, %p; ETT: / X_A0, a fraction) -> mean, #>0, #<0, values."""
    out = []
    for r in rows:
        x = lambda a: Fraction(Decimal(r[f'{VK[task]}_{a}']))
        out.append((x(hi) - x(lo)) * 100 if task == 'mit' else (x(hi) - x(lo)) / x('A0'))
    return sum(out) / len(out), sum(v > 0 for v in out), sum(v < 0 for v in out), out


def ref_label(part, task):
    """report only, no rounding box: the registered label thresholds applied to one decomposition term (ETT: lower = better)."""
    m, up, dn, vals = part
    n = len(vals)
    if task == 'mit':
        return 'better' if m >= Fraction(1, 2) and up >= 2 else 'worse' if m <= -Fraction(1, 2) and dn >= 2 else 'no clear difference'
    need = 8 if n == 12 else n
    return 'better' if m <= -Fraction(1, 100) and dn >= need else 'worse' if m >= Fraction(1, 100) and up >= need else 'no clear difference'


def judge(root, sha, check_art=True, sha3=None):
    data = {t: load(root, t, (sha3 or sha) if t == 'mit' else sha, check_art) for t in ('mit', 'ett')}
    res = {}
    for c in (F, SF):
        v = {}
        for t in ('mit', 'ett'):
            rows = [data[t][k][0] for k in keys(t) if k[0] == c]
            pairs = [(Decimal(r[f'{VK[t]}_SWA']), Decimal(r[f'{VK[t]}_A0'])) for r in rows]
            v[t] = Q.mit_verdict(pairs) if t == 'mit' else Q.ett_verdict(pairs)
            v['E ' + t] = Q.energy([(Decimal(r['fft_SWA']), Decimal(r['fft_A0'])) for r in rows])
            v['parts ' + t] = {name: common_den(rows, t, hi, lo) for name, hi, lo in
                               (('averaging', 'SWA', 'LASTBN'), ('restart + extra training', 'LASTBN', 'A0BN'),
                                ('BN recomputation', 'A0BN', 'A0'), ('total', 'SWA', 'A0'))}
        v['screen'] = screen2(v)
        res[c] = v
    inter = {}
    for t in ('mit', 'ett'):
        dF = res[F][t]['d' if t == 'mit' else 'r']
        dS = res[SF][t]['d' if t == 'mit' else 'r']
        x = [a - b for a, b in zip(dF, dS)]
        inter[t] = (sum(x) / len(x), x)
    return data, res, inter


def fmt(x, n=3):
    return f'{float(x):+.{n}f}'


def report_lines(data):
    """report only (Codex AQ P2-8): AdamW update counts, firing rates, interpolation, phase times, GPU memory, from swa_result.json."""
    L = ['## report from swa_result.json (no verdict)']
    for t in ('mit', 'ett'):
        for c in (F, SF):
            js = [data[t][k][2] for k in keys(t) if k[0] == c and data[t][k][2] is not None]
            if not js:
                continue
            never = sorted({n for j in js for g in j['groups'] for n in g.get('never_updated_names', [])})
            nmax = max(sum(g.get('tensors_never_updated', 0) for g in j['groups']) for j in js)
            fr = [(float(j['arms']['SWA']['energy']['firing_rate']), float(j['arms']['A0']['energy']['firing_rate'])) for j in js]
            ph = {}
            for j in js:
                for k_, x in j.get('phase_s', {}).items():
                    ph[k_] = ph.get(k_, 0.) + float(x)
            mem = max((j.get('gpu_peak_alloc_MiB') or 0.) for j in js)
            L.append(f"- {t} {NAME[c]}: tensors never updated by AdamW (no gradient) up to {nmax} per run {never[:4]}; "
                     f"firing rate SWA / A0 mean {sum(a / b for a, b in fr) / len(fr):.4f}; phase seconds (sum over runs) "
                     + ', '.join(f'{k_} {x:.0f}' for k_, x in ph.items()) + f"; GPU peak allocated {mem:.0f} MiB")
            for k in keys(t):
                j = data[t][k][2]
                if k[0] == c and j is not None and j.get('interp'):
                    vk = 'f1' if t == 'mit' else 'mae'
                    L.append(f"  - interpolation {where_of(t, k)} (w_hat -> w_SWA, BN recomputed): "
                             + ', '.join(f"t {p['t']:.1f}: {p['val'][vk]:.6f}" for p in j['interp']))
    return L


def write(out, data, res, inter, sha):
    L = [f'# qa23 / E25 judge (SWA validation screen), sha {sha}, tag {TAG}', '']
    for c in (F, SF):
        v = res[c]
        L.append(f'## {NAME[c]} ({c})')
        m, e = v['mit'], v['ett']
        L.append(f"- MIT-BIH: label {m['label']}{' (withheld)' if m['label_withheld'] else ''}, bar {'met' if m['bar'] else 'not met'}"
                 f"{' (withheld)' if m['bar_withheld'] else ''}, mean {fmt(m['mean'])} %p, d = {', '.join(fmt(x) for x in m['d'])}; "
                 f"E {float(v['E mit'][0]):.4f} [{float(v['E mit'][1]):.4f}, {float(v['E mit'][2]):.4f}]")
        L.append(f"- ETT: label {e['label']}{' (withheld)' if e['label_withheld'] else ''}, bar {'met' if e['bar'] else 'not met'}"
                 f"{' (withheld)' if e['bar_withheld'] else ''}, R {fmt(e['R'] * 100)} %, r < 0 in {sum(x < 0 for x in e['r'])} / 12; "
                 f"E {float(v['E ett'][0]):.4f} [{float(v['E ett'][1]):.4f}, {float(v['E ett'][2]):.4f}]")
        s = v['screen']
        L.append(f"- screen: **{s[0]}** ({s[1]}); setting status {json.dumps({k: list(x) for k, x in s[2].items()})}")
        for t in ('mit', 'ett'):
            L.append(f"- report ({t}, no verdict; reference label = the registered thresholds without the rounding box): " + '; '.join(
                f"{name} mean {fmt(p[0] if t == 'mit' else p[0] * 100)}{' %p' if t == 'mit' else ' %'} (+{p[1]} / -{p[2]}, "
                f"reference {ref_label(p, t)})" for name, p in v['parts ' + t].items()))
        L.append('')
    L.append(f"## interaction (report): MIT-BIH d_F - d_SF mean {fmt(inter['mit'][0])} %p; ETT r_F - r_SF mean {fmt(inter['ett'][0] * 100)} %")
    L.append('')
    L.append('## runs (b, N, K, steps, move_last, move_swa, bn_batches)')
    for t in ('mit', 'ett'):
        for k in keys(t):
            r = data[t][k][0]
            L.append(f"- {t} {NAME[k[0]]} {k[1] or ''}{':' + k[2] if k[2] else ''} s{k[3]}: b {r['b']} N {r['N']} K {r['K']} steps {r['steps']} "
                     f"move {r['move_last']} / {r['move_swa']} bn {r['bn_batches']}")
    L.append('')
    L += report_lines(data)
    txt = '\n'.join(L) + '\n'
    if out:
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, 'summary.md'), 'w').write(txt)
        open(os.path.join(out, 'decision.json'), 'w').write(json.dumps(decision(res), indent=1) + '\n')
    return txt


def decision(res):
    """every setting's label / bar with their withheld flags and the bar / energy status (Codex AQ P2-5)."""
    dj = {}
    for c in (F, SF):
        v = res[c]
        st = v['screen'][2]
        dj[NAME[c]] = {'screen': v['screen'][0], 'reason': v['screen'][1], 'settings': {
            t: {'label': v[t]['label'], 'label_withheld': v[t]['label_withheld'], 'bar': v[t]['bar'],
                'bar_withheld': v[t]['bar_withheld'], 'bar_status': st[t][0], 'energy_status': st[t][1]} for t in ('mit', 'ett')}}
    return dj


# ---- source checks (no torch) and the manifest builder (torch) -----------------------------------------------------------------
def src_lines(raw, task, k):
    """(RESULT lines, SKIP count) of one source key in raw, by fields (the rule of swa_posthoc.find_src)."""
    c, ds, pl, s = k
    hits, skips = [], 0
    for ln in open(raw, encoding='utf-8'):
        ln = ln.rstrip('\n')
        is_res, is_skip = ln.startswith('RESULT '), ln.startswith('SKIP')
        if not (is_res or is_skip):
            continue
        if is_res:
            t = Q.parse_line(ln, raw)
        else:
            t = {}
            for tok in ln.split():
                if '=' in tok:
                    a, b = tok.split('=', 1)
                    if a in t and a in ('cond', 'seed', 'ds', 'pl', 'val', 'pe'):
                        raise Fail(f'{raw}: a SKIP line repeats {a}')
                    t.setdefault(a, b)
        if t.get('cond') != c or t.get('seed') != s:
            continue
        if task == 'ett':
            other = (t.get('ds', ds) != ds or t.get('pl', pl) != pl) if is_skip else (t.get('ds') != ds or t.get('pl') != pl)
        else:
            other = (t.get('val', '1') != '1' or t.get('pe', '0') != '0') if is_skip else (t.get('val') != '1' or t.get('pe') != '0')
        if other:
            continue
        if is_skip:
            skips += 1
        else:
            hits.append(ln)
    return hits, skips


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def verify_entry(task, k, e, where):
    """the entry's line is the one RESULT of its key in its raw file (no SKIP), its folder / files exist without links and match."""
    for p in (e['raw'], e['dir']):
        if os.path.realpath(p) != p:
            raise Fail(f'{where}: a link in {p}')
    hits, skips = src_lines(e['raw'], task, k)
    if skips or len(hits) != 1 or hashlib.sha256(hits[0].encode()).hexdigest() != e['line_sha']:
        raise Fail(f'{where}: the source key has {len(hits)} RESULT / {skips} SKIP lines or the line is not the pinned one')
    if Q.parse_line(hits[0], where)['dir'] != e['dir']:
        raise Fail(f'{where}: the RESULT dir is not the manifest dir')
    for rel, h in e['files'].items():
        p = os.path.join(e['dir'], rel)
        if os.path.realpath(p) != p or not os.path.isfile(p) or sha_file(p) != h:
            raise Fail(f'{where}: source file {rel} missing, linked or not its sha256')


def precheck(which):
    if which == 's2':
        seen = {}
        for ln in open(QA21_ETT, encoding='utf-8'):
            h = hashlib.sha256(ln.rstrip('\n').encode('utf-8')).hexdigest()
            for k, v in SRC_PINS.items():
                if v == h:
                    seen[k] = seen.get(k, 0) + 1
        bad = [k for k in SRC_PINS if seen.get(k) != 1]
        if bad:
            raise Fail(f'precheck s2: pinned rows not found exactly once: {bad[:4]}')
        F12 = {k: v for k, v in SRC_PINS.items() if k[0] == F}
        q22 = set(Q.QA21_ROWS.values()) if isinstance(Q.QA21_ROWS, dict) else set()
        if q22 and not set(F12.values()) <= q22:
            raise Fail('precheck s2: the 12 F pins differ from the qa22 judge pins of the same rows')
        n = 0
        for t in ('ett', 'mit'):
            m = strict_json(SOURCES) if os.path.isfile(SOURCES) else None
            if m is None:
                raise Fail(f'{SOURCES}: missing')
            for k in keys(t):
                if t == 'mit' and k[0] == SF:
                    continue
                e = entry_ok(t, k, m.get(mkey(t, k), {}), mkey(t, k))
                verify_entry(t, k, e, mkey(t, k))
                n += 1
        return (f'PRECHECK s2 PASS: 24 pinned qa21 ETT rows found once each (F pins = qa22 pins: {bool(q22)}); {n} manifest '
                f'sources (24 ETT + 3 MIT-BIH F) verified: one RESULT / no SKIP per key, folders and 4 files each by sha256')
    man = manifest('mit')
    for k, e in man.items():
        verify_entry('mit', k, e, mkey('mit', k))
    return f'PRECHECK s3 PASS: {len(man)} MIT-BIH sources verified (3 F from {os.path.basename(SOURCES)}, 3 Spikformer(DE) from {os.path.basename(S3_PINS)})'


def build_sources(which, s1raw=None):
    """the manifest (torch; values never printed): which = prereg (24 ETT + 3 MIT-BIH F) or s3sf (the 3 S1 Spikformer(DE) runs)."""
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location('swa_posthoc', os.path.join(os.path.dirname(HERE), 'classification', 'swa_posthoc.py'))
    SP = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SP)
    todo = []
    if which == 'prereg':
        todo += [('ett', k, QA21_ETT) for k in keys('ett')]
        todo += [('mit', k, Q22G if k[3] == '42' else Q22V) for k in keys('mit') if k[0] == F]
    elif which == 's3sf':
        if not s1raw:
            raise Fail('--build-sources s3sf needs --s1raw')
        todo += [('mit', k, os.path.abspath(s1raw)) for k in keys('mit') if k[0] == SF]
    else:
        raise Fail(f'--build-sources {which}')
    out, cfgs = {}, {}
    for t, k, raw in todo:
        c, ds, pl, s = k
        where = mkey(t, k)
        if os.path.realpath(raw) != raw:
            raise Fail(f'{where}: a link in the raw path')
        hits, skips = src_lines(raw, t, k)
        if skips or len(hits) != 1:
            raise Fail(f'{where}: {len(hits)} RESULT / {skips} SKIP lines (want 1 / 0)')
        row = Q.parse_line(hits[0], where)
        lsha = hashlib.sha256(hits[0].encode()).hexdigest()
        if t == 'ett' and lsha != SRC_PINS[k] or t == 'mit' and c == F and lsha != S3F_PINS[k]:
            raise Fail(f'{where}: the line is not the pinned one')
        d = row['dir']
        if os.path.realpath(d) != d:
            raise Fail(f'{where}: a link in the run folder')
        files = {rel: sha_file(os.path.join(d, rel)) for rel in SRC_FILES[t]}
        cfg = torch.load(os.path.join(d, SRC_FILES[t][0]), map_location='cpu')
        if t == 'ett':
            b_s, _, N_s = row['best_epoch_val_epochs'].split(':')
            b, N = int(b_s), int(N_s)
        else:
            b, N = 29, 30
        SP.recipe_check(cfg, t, c, s, ds, pl, b if t == 'ett' else None, N if t == 'ett' else None)
        out[where] = {'raw': raw, 'line_sha': lsha, 'dir': d, 'files': files, 'cfg_core': SP.cfg_core_sha(cfg), 'b': b, 'N': N}
        cfgs[where] = cfg
        entry_ok(t, k, out[where], where)
    # one core per (task, cond, ds); the two models differ only in the registered structural keys
    groups = {}
    for where, e in out.items():
        t, c, s = where.split('|')[:3]
        ds = where.split('|')[3] if t == 'ett' else ''
        groups.setdefault((t, c, ds), set()).add(e['cfg_core'])
    if any(len(v) != 1 for v in groups.values()):
        raise Fail(f'config cores differ inside a group: {[g for g, v in groups.items() if len(v) != 1]}')
    allowed = set(SP.COND_KEYS) | set(SP.VARY)
    if which == 'prereg':
        for ds in ('ETTh1', 'ETTm1'):
            a = cfgs[mkey('ett', (F, ds, '96', '42'))]; b_ = cfgs[mkey('ett', (SF, ds, '96', '42'))]
            diff = {x for x in set(a) | set(b_) if SP.canon(a.get(x, '<absent>')) != SP.canon(b_.get(x, '<absent>'))}
            if not diff <= allowed:
                raise Fail(f'ETT {ds}: F and Spikformer(DE) configs differ outside the registered keys: {sorted(diff - allowed)}')
    else:
        m = strict_json(SOURCES)
        e42 = m[mkey('mit', (F, None, None, '42'))]
        a = torch.load(os.path.join(e42['dir'], SRC_FILES['mit'][0]), map_location='cpu')
        b_ = cfgs[mkey('mit', (SF, None, None, '42'))]
        diff = {x for x in set(a) | set(b_) if SP.canon(a.get(x, '<absent>')) != SP.canon(b_.get(x, '<absent>'))}
        if not diff <= allowed:
            raise Fail(f'MIT-BIH: F and Spikformer(DE) configs differ outside the registered keys: {sorted(diff - allowed)}')
    return out, groups


def pin_of(v):
    """--pin mit <cond> <seed> | ett <cond> <seed> <ds> <pl> -> the registered sha256 of that source RESULT line."""
    if len(v) == 3 and v[0] == 'mit':
        t, k = 'mit', (v[1], None, None, v[2])
    elif len(v) == 5 and v[0] == 'ett':
        t, k = 'ett', (v[1], v[3], v[4], v[2])
    else:
        raise Fail('--pin mit <cond> <seed> | ett <cond> <seed> <ds> <pl>')
    if k not in keys(t):
        raise Fail(f'--pin: no registered source row {k}')
    pn = pins(t) if not (t == 'mit' and k[0] == F) else {kk: e['line_sha'] for kk, e in manifest_f_only().items()}
    if k not in pn:
        raise Fail(f'--pin: no registered source row {k}')
    return pn[k]


def manifest_f_only():
    """the MIT-BIH F entries alone (they are in SOURCES; S3_PINS is not needed for them)."""
    m = strict_json(SOURCES)
    return {k: entry_ok('mit', k, m[mkey('mit', k)], mkey('mit', k)) for k in keys('mit') if k[0] == F}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha')
    ap.add_argument('--sha3')
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--out')
    ap.add_argument('--precheck', choices=('s2', 's3'))
    ap.add_argument('--pin', nargs='+')
    ap.add_argument('--check-only', choices=('mit', 'ett'))
    ap.add_argument('--build-sources', choices=('prereg', 's3sf'))
    ap.add_argument('--s1raw')
    a = ap.parse_args()
    try:
        if a.build_sources:
            if not a.out or os.path.exists(a.out):
                raise Fail('--build-sources needs a new --out file')
            out, groups = build_sources(a.build_sources, a.s1raw)
            with open(a.out, 'w') as f:
                json.dump(out, f, indent=1, sort_keys=True)
                f.write('\n')
            print(f'BUILD {a.build_sources}: {len(out)} sources, {len(groups)} config groups (one core each), recipe checked; '
                  f'written {a.out} (sha256 {sha_file(a.out)})')
            return 0
        if a.precheck:
            print(precheck(a.precheck))
            return 0
        if a.pin:
            print(pin_of(a.pin))
            return 0
        if not a.sha:
            raise Fail('--sha required')
        if a.check_only:
            t = a.check_only
            n = len(load(a.root, t, (a.sha3 or a.sha) if t == 'mit' else a.sha))
            print(f'CHECK {t} PASS: {n} rows and their swa_result.json (no verdict computed)')
            return 0
        data, res, inter = judge(a.root, a.sha, sha3=a.sha3)
        print(write(a.out, data, res, inter, a.sha if not a.sha3 or a.sha3 == a.sha else f'{a.sha} (ETT) / {a.sha3} (MIT-BIH)'))
        return 0
    except Fail as e:
        print(f'FAIL (no verdict): {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
