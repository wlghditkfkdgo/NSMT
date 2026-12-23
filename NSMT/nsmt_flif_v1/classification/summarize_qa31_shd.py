"""MODI 2026-12-23 (qa31 / E33; to be pre-registered in docs/MODI_PROJECT_LOG.md). SHD judge of the dendrite proposal stage 1
(scripts/qa31_driver.sh, run_shd_qa30.sh, train_shd_qa30.py; user request 12-23 "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5
seed, 30 run)를 사전 등록"). The protocol, row checks, artifact checks and gate are those of summarize_qa30_shd.py (same trainer, same
RESULT fields); this judge adds the three query readouts and reads the stored qa30 rows it compares with.

Protocol: SHD 10 ms x 1 s -> 100 tokens of 700 counts; training = official train without speaker 9 (7,329), validation = speaker 9
(827), checkpoint = best validation accuracy (earlier epoch on ties), the official test (2,264) once. Key = test accuracy (%p).
Seeds 42 / 7 / 2026 / 123 / 1024; no relative position bias (pe 0).
  F   pop LIF (na) memd query: q = BN(m), m = the last Neocortex layer's reset-before soma membrane      stored (qa30, 72a795f44)
  Q0  q = BN(W0 m), W0 = Linear(D, D) (--neo_qform soma_proj)                                         new
  Q1  q = BN(W1 r), r = the last layer's 4 branch states (tau 4 / 8 / 16 / 32, non-resetting, holding token t), flattened
      branch-major [4D], W1 = Linear(4D, D) (--neo_qform branch_proj)                                  new
  Q2  q = LIF_q(BN(W1 r)) over the T_h steps (spikes; --neo_qform branch_proj_lif)                    new
  L   late additive fusion (qa30), D = Spikformer(DE) (qa30)                                           stored, report only
Registered comparisons (d_s = acc_A,s - acc_B,s in %p, exact count ratios): G1 Q1 - Q0 (main: the 4 branch states vs the soma
membrane, each through a learned projection + BN, graded; a retrained comparison of two readout configurations), G2 Q1 - Q2 (graded
vs spike query on the same readout; positive = graded better), G3 Q1 - F, G4 Q0 - F; G3 = G1 + G4 seed by seed (not independent
evidence). Report only (Codex BN P2-5: per-seed gaps, mean, sign counts, energy ratio; no verdict / bar / reading): Q2 - F, Q1 - L,
Q1 - D, and the speaker-4/5 and macro-F1 gaps of G1 - G4.
accuracy_verdict: better = mean >= +0.5 and >= 4 of 5 seeds positive; worse = mean <= -0.5 and >= 4 of 5 negative; else no clear
difference (exact, never on a rounding boundary). Bars (separate adoption indicators): bar A = mean >= +0.1 and mean syn energy A / B
<= 1.5; bar B (reverse) = mean <= -0.1 and B / A <= 1.5; a bar that flips with the energies moved by half their last printed digit is
'withheld'. Reading: shown (better), reversed (worse); for no clear difference: bar only (bar A pass), reverse bar only (bar B pass),
bar withheld (a bar withheld; the verdict stands), not shown. The joint direction label uses the accuracy verdict only (Codex BN P1-2).
Q2 query activity (registered low-activity warning for G2, Codex BN P2-7): the firing of the query LIF of the tested weights
(diag.csv column fr:data_block.0.ssa.q_lif.neuron, the first 256 validation samples, 'testing' mode, 6 significant digits) >= 0.001 in
every seed -> pass; otherwise 'low activity': the G2 label is withheld (the G2 numbers stand; not a proof of silence). Report only:
the branch-block weight shares of W1 (|W1[:, k D:(k + 1) D]|_F^2 / |W1|_F^2 in the tested weights checkpoint.pth, Q1 / Q2).
Fail-closed (Stop, exit 2): the qa30 row checks on every row (new and stored), the stored file = its registered sha256 and sha, the
new rows exactly Q0 / Q1 / Q2 x 5 seeds with the registered sha, parameter counts and spiking-layer counts, and (registered reading)
the gate re-checked (--gate_raw) and the artifacts of every new run: folder names, config.pt = the full manifest
qa31_shd_config_manifest.json (+ run-specific keys = the row / folder), checkpoint.pth and best+model.pt = the registered state-dict
signature of the condition (KEYSIG; finite values), the exact headers of final+result.csv / best_log_0.csv / speaker_result.csv /
attn_ops.csv / diag.csv (no repeated column), test_probs.npz reproducing the counts, diag validation accuracy = the epoch log, firing
and silent fractions in [0, 1], attention adds finite >= 0 with attn_uJ = 0.9 pJ x adds (zero recorded, Codex BN P1-3).
Gate (--gate): the new rows are exactly {(F, 0, 42)} with epochs 1 and equal the committed qa30 smoke row in the 35 fields other than
time_s / sha / dir. --precheck: the stored rows, the gate reference and the config manifest load (hashes, row checks).
usage (classification folder):
  python summarize_qa31_shd.py --raw R --sha S --out O --npz N --log_root L --gate_raw G [--stored results/flif-v1-shd-qa30/raw.txt]
  python summarize_qa31_shd.py --gate --raw G --ref results/flif-v1-shd-qa30-smoke/raw.txt --sha S
  python summarize_qa31_shd.py --precheck --sha S
"""
import argparse
import contextlib
import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import statistics as st
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026', '123', '1024')
NEWC = ('Q0', 'Q1', 'Q2')
OLDC = ('F', 'M', 'S', 'P', 'L', 'D')                                 # the stored qa30 file (all parsed; F / L / D used)
CONDS = OLDC + NEWC
QFORM = {'Q0': 'soma_proj', 'Q1': 'branch_proj', 'Q2': 'branch_proj_lif'}
NEED = 4
KEYS = ('exp dataset cond pe seed epochs epochs_run acc macro_f1 n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
        'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
        'acc_unseen45 macro_f1_unseen45 n_unseen45 acc_seen_train n_seen_train acc_val_spk n_val_spk best_epoch val_acc_best params '
        'params_used time_s sha dir').split()
FIXED = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', pe='0', epochs='50', epochs_run='50', n='2264', n_unseen45='1840',
             n_seen_train='381', n_val_spk='43')
NVAL = 827
SUBN = dict(unseen45=1840, seen_train=381, val_spk=43)
# registered parameter counts (created / used without the weak decoder): qa30's + Q0 = F + W0 128 x 128 (16,384), Q1 = Q2 = F + W1
# 512 x 128 (65,536; Q2's query LIF has no parameter) (measured from the built models, check_qa31_build.py b2)
PARAMS = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
          'D': (192256, 192256), 'Q0': (406528, 316928), 'Q1': (455680, 366080), 'Q2': (455680, 366080)}
NLAYERS = dict(F=10, M=10, S=10, P=10, L=10, D=8, Q0=10, Q1=10, Q2=11)   # spiking layers counted by syops (smoke rows; Q2 + q_lif)
E_AC, E_MAC = 0.9, 4.6
ENERGY = ('syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ')
UNIT = ('acc', 'macro_f1', 'syops_firing_rate', 'rho_hippo', 'acc_unseen45', 'macro_f1_unseen45', 'acc_seen_train', 'acc_val_spk',
        'val_acc_best')
OUTWARD = 1 + 1e-6
NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
STORED_RAW = os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'raw.txt')
STORED_RAW_SHA = '2da96542e1ea190d3c27f38b8656d64387b30fa74c56faaef4e6a4bc1f722cb2'   # = qa30 manifest.json raw_sha256
STORED_SHA = '72a795f44'
REF_SHA = 'a938342727f3936527856a556b13d1f4191603b3220189b27ea351151cbc00bb'          # the committed qa30 smoke rows
REF_KEYS = {('F', '0', '42'), ('D', '0', '42'), ('M', '0', '42'), ('P', '0', '42'), ('S', '0', '42'), ('L', '0', '42'), ('F', '1', '42')}
GATE_KEYS = {('F', '0', '42')}
GATE_SKIP = ('time_s', 'sha', 'dir')
GATE_PARAMS = {('F', '0'): PARAMS['F']}
QACT = 0.001                                                         # Q2 query activity: best-epoch query-LIF firing >= 0.1 %
PARENT = (r'(\d{6})\+{c}_pe0\+seed{s}\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
          r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+50\+lr\+0\.001\+gating\+attn')
BASE = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1' + x + '_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
        for c, x in dict(Q0='_nqf0', Q1='_nqf1', Q2='_nqf2').items()}
CFG_COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0,
                  alpha=0.0, tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4,
                  wd_exclude_1d=1, epoch=50, hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False,
                  model='myModel', ssa_pe=0, num_classes=20, num_channels=700, seq_len=100, time_num_layers=2,
                  neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0)
CFG_NEO = dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
               neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
CFG = {c: dict(CFG_NEO, neo_qform=f) for c, f in QFORM.items()}
CFG_DEFAULT = dict(neo_mtq='none', neo_key_neo=0, neo_mcal=0)
FLAGS = []
# Codex BN P2-2: the full config.pt of a new run (base + delta + run-specific keys; make_qa31_manifest.py --task shd)
MANIFEST = os.path.join(HERE, 'qa31_shd_config_manifest.json')
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
           'best_val_acc')
# Codex BN P1-4: the registered Q2 query-LIF column (exactly once for Q2, absent for Q0 / Q1) and the exact headers of the run files
QLCOL = 'fr:data_block.0.ssa.q_lif.neuron'
DIAG_HEAD = ['epoch', 'fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron',
             'fr:time_block.Mem.1.lif.neuron', 'fr:data_block.0.ssa.k_lif.neuron', 'fr:data_block.0.ssa.v_lif.neuron', QLCOL,
             'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
             'fr:data_block.0.mlp.fc2.lif.neuron', 'silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron',
             'silent:time_block.Mem.1.lif.neuron', 'q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
FR_HEAD = (['weights', 'score', 'acc', 'macro_f1'] + [f'f1_{i}' for i in range(20)]
           + ['n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
              'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers',
              'kappa'])
FR_SAME = ('acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
           'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers')
BL_HEAD = ['epoch', 'train_loss', 'train_ce', 'val_acc', 'val_macro_f1']
SPK_HEAD = (['acc_all', 'macro_f1_all', 'n_all', 'acc_unseen45', 'macro_f1_unseen45', 'n_unseen45', 'acc_seen_train', 'macro_f1_seen_train',
             'n_seen_train', 'acc_val_spk', 'macro_f1_val_spk', 'n_val_spk'] + [f'acc_spk{k}' for k in range(12)])
AO_HEAD = ['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ']
# Codex BN P2-1: sha256 of the sorted "key:shape:dtype" lines of the state dict (checkpoint.pth and best+model.pt), per condition, from the
# 1-epoch smoke runs at the registering code (the stored qa30 F checkpoint has the F signature)
KEYSIG = {'F': '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b',
          'Q0': '80486b2e97bc605e44b90bd53f9045790fd982ae7394c676d03a28b3ed683af9',
          'Q1': '3082414acea6581ad0f14cdc701f70fafc0b5f89d960cd2c4ee21387fb0fbf44',
          'Q2': 'a00eadbd316e3d63ea9cd067a2bd3b4adef93db1b25e8ca08a3a59b1c2e90a02'}
QLIF_KEYS = ['data_block.0.ssa.q_lif.neuron.b', 'data_block.0.ssa.q_lif.neuron.tau']


def diag_head(c):
    return [h for h in DIAG_HEAD if h != QLCOL or c == 'Q2']
SETTING = 'SHD, 100 tokens, relative position bias off'
DPAR = {'G1': 65536 - 16384, 'Q1F': 65536, 'Q0F': 16384}


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def fnum(d, k, where):
    try:
        v = float(d[k])
    except (ValueError, KeyError):
        stop(f'{where}: {k}={d.get(k)} is not a number')
    if not math.isfinite(v):
        stop(f'{where}: {k}={d[k]} is not finite')
    return v


def count(d, k, n, where):
    """the exact count behind a 6-decimal accuracy k / n"""
    v = fnum(d, k, where)
    c = round(v * n)
    if not 0 <= c <= n or abs(v - c / n) > 5e-7 * OUTWARD:
        stop(f'{where}: {k}={d[k]} is not a count ratio over {n}')
    return c


def half(sv):
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2) or '')) * OUTWARD


def tokens(ln, where):
    t = ln.split()
    if not t or t[0] != 'RESULT':
        stop(f'{where}: not a RESULT line ({(t[0] if t else "")[:20]})')
    kv = [x.split('=', 1) for x in t[1:]]
    if any(len(x) != 2 for x in kv):
        stop(f'{where}: a token without =')
    if len({k for k, _ in kv}) != len(kv):
        stop(f'{where}: a key given twice')
    d = dict(kv)
    if list(d) != KEYS:
        stop(f'{where}: fields differ from the registered set / order: {sorted(set(d) ^ set(KEYS))[:8]}')
    return d


def check_row(d, where, fixed, params=None):
    for k, v in fixed.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (want {v})')
    if d['cond'] not in CONDS:
        stop(f'{where}: unexpected condition {d["cond"]}')
    if d['seed'] not in SEEDS:
        stop(f'{where}: unexpected seed {d["seed"]}')
    for k in KEYS:
        if k not in ('exp', 'dataset', 'cond', 'pe', 'seed', 'sha', 'dir', 'rho_neo'):
            fnum(d, k, where)
    for k in UNIT:
        if not 0 <= fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    for k in ENERGY + ('total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M'):
        if not fnum(d, k, where) > 0:
            stop(f'{where}: {k}={d[k]} <= 0')
    ac, mac, tot = fnum(d, 'AC_op_M', where), fnum(d, 'MAC_op_M', where), fnum(d, 'total_op_M', where)
    if ac + mac > tot + 1e-4:
        stop(f'{where}: AC_op_M + MAC_op_M > total_op_M')
    syn = fnum(d, 'syn_energy_uJ', where)
    if abs(syn - (E_AC * ac + E_MAC * mac)) > (E_AC + E_MAC) * 5e-5 * OUTWARD + 5e-7:
        stop(f'{where}: syn_energy_uJ {syn} != 0.9 AC + 4.6 MAC = {E_AC * ac + E_MAC * mac:.6f}')
    for k in ('fft', 'direct'):
        if abs(fnum(d, f'total_{k}_uJ', where) - syn - fnum(d, f'neuron_model_{k}_uJ', where)) > 2e-6:
            stop(f'{where}: total_{k}_uJ != syn_energy_uJ + neuron_model_{k}_uJ')
    if d['cond'] == 'D':
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: D has no Neocortex)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')
    for k in ('params', 'params_used', 'time_s', 'best_epoch', 'n_spiking_layers', 'epochs', 'epochs_run'):
        if not re.fullmatch(r'0|[1-9]\d*', d[k]):
            stop(f'{where}: {k}={d[k]} is not a whole number')
    if int(d['n_spiking_layers']) != NLAYERS[d['cond']]:
        stop(f'{where}: n_spiking_layers={d["n_spiking_layers"]} (want {NLAYERS[d["cond"]]})')
    if not 0 <= int(d['best_epoch']) < int(d['epochs']):
        stop(f'{where}: best_epoch={d["best_epoch"]} outside 0..{int(d["epochs"]) - 1}')
    want = PARAMS.get(d['cond']) if params is None else params.get((d['cond'], d['pe']))
    if want is None or (int(d['params']), int(d['params_used'])) != want:
        stop(f'{where}: params {d["params"]} / {d["params_used"]} (want {want})')
    if d['params_M'] != f'{int(d["params"]) / 1e6:.6f}':
        stop(f'{where}: params_M={d["params_M"]} (want params / 1e6)')
    k_all = count(d, 'acc', 2264, where)
    k_u = count(d, 'acc_unseen45', 1840, where)
    k_s = count(d, 'acc_seen_train', 381, where)
    k_v = count(d, 'acc_val_spk', 43, where)
    if k_u + k_s + k_v != k_all:
        stop(f'{where}: speaker subsets {k_u} + {k_s} + {k_v} != {k_all} correct')
    count(d, 'val_acc_best', NVAL, where)
    if not re.fullmatch(r'[0-9a-f]{7,40}', d['sha']):
        stop(f'{where}: sha={d["sha"]}')
    d['_k'], d['_ku'], d['_ks'], d['_kv'] = k_all, k_u, k_s, k_v
    return d


def lines_of(path, where):
    if not os.path.isfile(path):
        stop(f'{path}: missing')
    out = []
    for i, ln in enumerate(open(path), 1):
        if not ln.strip():
            stop(f'{where}:{i}: empty line')
        out.append((f'{where}:{i}', ln))
    return out


def parse(path, conds, sha, where_name):
    rows = {}
    for where, ln in lines_of(path, where_name):
        d = check_row(tokens(ln, where), where, FIXED)
        if d['cond'] not in conds:
            stop(f'{where}: condition {d["cond"]} not registered in this file ({conds})')
        if d['sha'] != sha:
            stop(f'{where}: sha={d["sha"]} (want {sha})')
        key = (d['cond'], d['seed'])
        if key in rows:
            stop(f'{where}: duplicate {key}')
        rows[key] = d
    for c in conds:
        for s in SEEDS:
            if (c, s) not in rows:
                stop(f'{where_name}: ({c}, seed {s}) missing')
    return rows


def load_stored(path):
    h = sha256(path)
    if h != STORED_RAW_SHA:
        stop(f'stored rows {path}: sha256 {h} (want {STORED_RAW_SHA})')
    return parse(path, OLDC, STORED_SHA, 'stored qa30')


# ---------------------------------------------------------------------------------------------------------------- gate (P1-1)
def gate(raw, ref, sha):
    h = sha256(ref)
    if h != REF_SHA:
        stop(f'gate reference {ref}: sha256 {h} (want {REF_SHA})')
    R = {}
    for where, ln in lines_of(ref, 'ref'):
        d = tokens(ln, where)
        k = (d['cond'], d['pe'], d['seed'])
        if k in R:
            stop(f'{where}: duplicate {k}')
        R[k] = d
    if set(R) != REF_KEYS:
        stop(f'gate reference keys {sorted(R)}')
    G = {}
    for where, ln in lines_of(raw, 'gate'):
        d = check_row(tokens(ln, where), where, dict(FIXED, epochs='1', epochs_run='1'), params=GATE_PARAMS)
        if d['sha'] != sha:
            stop(f'{where}: sha={d["sha"]} (want the registered {sha})')
        k = (d['cond'], d['pe'], d['seed'])
        if k in G:
            stop(f'{where}: duplicate {k}')
        G[k] = d
    if set(G) != GATE_KEYS:
        stop(f'gate rows {sorted(G)} (want exactly {sorted(GATE_KEYS)})')
    fields = [f for f in KEYS if f not in GATE_SKIP]
    bad = {k: [f for f in fields if G[k][f] != R[k][f]] for k in sorted(G)}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        stop('gate mismatch: ' + '; '.join(f'{k}: ' + ', '.join(f'{f} {G[k][f]} vs {R[k][f]}' for f in v[:6]) for k, v in bad.items()))
    print(f'gate PASS: {len(G)} rows {sorted(G)}, {len(fields)} fields each equal to the committed smoke rows (reference sha256 '
          f'{REF_SHA[:12]}, run sha {sha})')
    return dict(rows=len(G), fields=len(fields))


# ------------------------------------------------------------------------------------------------------------- artifacts (P1-3)
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(p, head, where):
    """a real (not linked) csv file whose header is exactly `head` with no repeated column (Codex BN P1-4 / P2-2); rows as dicts"""
    b = os.path.basename(p)
    if not os.path.isfile(p) or os.path.islink(p):
        stop(f'{where}: {b} missing or linked')
    with open(p, newline='') as f:
        rows = list(csv.reader(f))
    if not rows:
        stop(f'{where}: {b} is empty')
    h = rows[0]
    if len(set(h)) != len(h):
        stop(f'{where}: {b} repeats a column ({sorted(x for x in set(h) if h.count(x) > 1)[:4]})')
    if h != head:
        stop(f'{where}: {b} columns differ from the registered header ({sorted(set(h) ^ set(head))[:6] or "order"})')
    if any(len(r) != len(h) for r in rows[1:]):
        stop(f'{where}: {b} has a row of another width')
    return [dict(zip(h, r)) for r in rows[1:]]


def one_row(p, head, where):
    rows = read_csv(p, head, where)
    if len(rows) != 1:
        stop(f'{where}: {os.path.basename(p)} has {len(rows)} data rows (want 1)')
    return rows[0]


def sd_sig(sd):
    return hashlib.sha256('\n'.join(f'{k}:{tuple(v.shape)}:{v.dtype}' for k, v in sorted(sd.items())).encode()).hexdigest()


def check_sd(sd, c, where, what):
    """Codex BN P2-1: the state dict is the registered model of condition c (key / shape / dtype signature; Q2 alone carries the
    query-LIF buffers), every floating tensor finite"""
    import torch
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: {what} is not a state dict of tensors')
    if sd_sig(sd) != KEYSIG[c]:
        stop(f'{where}: {what} keys / shapes / dtypes are not the registered {c} model ({len(sd)} tensors)')
    q = sorted(k for k in sd if 'q_lif' in k)
    if q != (QLIF_KEYS if c == 'Q2' else []):
        stop(f'{where}: {what} query-LIF tensors {q}')
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        stop(f'{where}: {what} non-finite values in {bad[:4]}')


def macro_f1(y, p, k=20):
    c = [[0] * k for _ in range(k)]
    for a, b in zip(y, p):
        c[int(a)][int(b)] += 1
    f = []
    for i in range(k):
        tp = c[i][i]; fp = sum(c[j][i] for j in range(k)) - tp; fn = sum(c[i]) - tp
        f.append(0. if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / k


def load_test(npz):
    import numpy as np
    if not npz or sha256(npz) != NPZ_SHA:
        stop(f'{npz}: sha256 differs from the registered SHD npz')
    z = np.load(npz)
    yte, kte = np.asarray(z['y_test']), np.asarray(z['spk_test'])
    if yte.shape != (2264,) or sorted(set(yte.tolist())) != list(range(20)) or sorted(set(kte.tolist())) != list(range(12)):
        stop('npz test labels are not 0..19 or test speakers not 0..11')
    sub = dict(unseen45=np.isin(kte, (4, 5)), seen_train=~np.isin(kte, (4, 5, 9)), val_spk=kte == 9, spk4=kte == 4, spk5=kte == 5)
    if {k: int(sub[k].sum()) for k in SUBN} != SUBN:
        stop('npz test speaker subsets differ from 1840 / 381 / 43')
    return yte, sub


_MAN = {}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        m = json.load(open(MANIFEST))
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'cond', 'neo_qform'} \
                or set(m['runspec']) != set(RUNSPEC) or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


def same(g, v):
    """value and type (1.0 is not 1, True is not 1); lists element by element; a device by its string"""
    if isinstance(v, dict) and set(v) == {'__device__'}:
        return type(g).__name__ == 'device' and str(g) == v['__device__']
    if isinstance(v, list):
        return type(g) is list and len(g) == len(v) and all(same(a, b) for a, b in zip(g, v))
    return type(g) is type(v) and g == v


def cfg_problems(cfg, c, s, d):
    """config.pt of a new run: exactly the manifest keys (base + delta + run-specific), base / delta values with their types, the
    hand-written registered subset (CFG_COMMON / CFG / CFG_DEFAULT, independent of the manifest), and run-specific values that agree
    with the RESULT row d and its folder. d = None (build check, before training): the key set and run-specific values are not compared"""
    m = manifest()
    want = dict(m['base'], seed=int(s), cond=c, neo_qform=QFORM[c])
    hand = dict(CFG_COMMON, **CFG[c], **CFG_DEFAULT)
    bad = {}
    for k, v in list(want.items()) + list(hand.items()):
        if k not in cfg or not same(cfg[k], v):
            bad[k] = (cfg.get(k, '<missing>'), v)
    if d is None:
        return bad
    keys = set(want) | set(RUNSPEC)
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    run = dict(model_params=PARAMS[c][0], model_params_used=PARAMS[c][1], best_epoch=int(d['best_epoch']))
    for k, v in run.items():
        if not same(cfg.get(k), v):
            bad[k] = (cfg.get(k), v)
    if int(d['params']) != PARAMS[c][0] or int(d['params_used']) != PARAMS[c][1]:
        bad['params'] = (d['params'], d['params_used'])
    bv = cfg.get('best_val_acc')
    if type(bv) is not float or f'{bv:.6f}' != d['val_acc_best']:
        bad['best_val_acc'] = (bv, d['val_acc_best'])
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and f'/SHD/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    return bad


def artifacts(R, yte, sub, log_root):
    import numpy as np
    import torch
    root = os.path.realpath(log_root)
    seen, man, ext = {}, {}, {}
    for (c, s), d in sorted(R.items()):
        where = f'{c} seed {s}'
        rd = os.path.realpath(d['dir'])
        rel = os.path.relpath(rd, root).split(os.sep)
        if len(rel) != 4 or rel[0] != 'SHD' or not os.path.isdir(rd) or os.path.islink(d['dir']):
            stop(f'{where}: run folder {d["dir"]} is not log_root/SHD/<date>/<parent>/<base>')
        m = re.fullmatch(PARENT.replace('{c}', c).replace('{s}', s), rel[2])
        if not m or m.group(1) != rel[1] or rel[3] != BASE[c].format(s=s):
            stop(f'{where}: folder names {rel[2]} / {rel[3]} differ from the registered ones')
        if rd in seen:
            stop(f'{where}: run folder shared with {seen[rd]}')
        seen[rd] = where
        ms, lg = os.path.join(rd, 'model_state'), os.path.join(rd, 'log')
        cfg = torch.load(os.path.join(ms, 'config.pt'), map_location='cpu')
        bad = cfg_problems(cfg, c, s, d)
        if bad:
            stop(f'{where}: config.pt differs from the registration: {bad}')
        ck = os.path.join(ms, 'checkpoint.pth')
        bm = os.path.join(ms, 'best+model.pt')
        for f_ in (ck, bm):
            if not os.path.isfile(f_) or os.path.islink(f_) or os.path.getsize(f_) == 0:
                stop(f'{where}: {os.path.basename(f_)} missing / empty / linked')
        fr = one_row(os.path.join(lg, 'final+result.csv'), FR_HEAD, where)
        if fr['weights'] != 'best' or fr['score'] != d['acc']:
            stop(f'{where}: final+result.csv weights={fr["weights"]} score={fr["score"]}')
        if any(fr[k] != d[k] for k in FR_SAME):
            stop(f'{where}: final+result.csv differs from the RESULT row in {[k for k in FR_SAME if fr[k] != d[k]][:6]}')
        bl = read_csv(os.path.join(lg, 'best_log_0.csv'), BL_HEAD, where)
        if [r.get('epoch') for r in bl] != [str(e) for e in range(50)]:
            stop(f'{where}: best_log_0.csv has {len(bl)} rows (want epochs 0..49)')
        va = [fnum(r, 'val_acc', f'{where} best_log_0.csv') for r in bl]
        first = max(range(50), key=lambda e: (va[e], -e))
        if first != int(d['best_epoch']) or bl[first]['val_acc'] != d['val_acc_best']:
            stop(f'{where}: best_epoch {d["best_epoch"]} / {d["val_acc_best"]} is not the first validation maximum '
                 f'({first} / {bl[first]["val_acc"]})')
        if open(os.path.join(lg, 'best_epoch.txt')).read().split() != [d['best_epoch'], d['val_acc_best']]:
            stop(f'{where}: best_epoch.txt differs from the row')
        tpp = os.path.join(lg, 'test_probs.npz')
        tp = np.load(tpp)
        P, Y, U = tp['P'], tp['Y'], tp['units']
        if P.shape != (2264, 20) or not np.isfinite(P).all() or P.min() < 0 or np.abs(P.sum(1) - 1).max() > 1e-4 \
                or not np.array_equal(U, np.arange(2264)) or not np.array_equal(Y, yte):
            stop(f'{where}: test_probs.npz shape / finiteness / row sums / units / labels')
        p = P.argmax(1)
        k = dict(all=int((p == Y).sum()), **{n: int((p[mm] == Y[mm]).sum()) for n, mm in sub.items()})
        if (k['all'], k['unseen45'], k['seen_train'], k['val_spk']) != (d['_k'], d['_ku'], d['_ks'], d['_kv']):
            stop(f'{where}: test_probs.npz counts {k} differ from the row')
        u = sub['unseen45']
        for key, val in (('macro_f1', macro_f1(Y, p)), ('macro_f1_unseen45', macro_f1(Y[u], p[u]))):
            if abs(val - float(d[key])) > 5e-7 * OUTWARD:
                stop(f'{where}: {key} {d[key]} not reproduced from test_probs.npz ({val:.6f})')
        sp = one_row(os.path.join(lg, 'speaker_result.csv'), SPK_HEAD, where)
        for a_, b_ in (('acc_all', 'acc'), ('n_all', 'n'), ('macro_f1_all', 'macro_f1'), ('acc_unseen45', 'acc_unseen45'),
                       ('macro_f1_unseen45', 'macro_f1_unseen45'), ('n_unseen45', 'n_unseen45'), ('acc_seen_train', 'acc_seen_train'),
                       ('n_seen_train', 'n_seen_train'), ('acc_val_spk', 'acc_val_spk'), ('n_val_spk', 'n_val_spk')):
            if sp.get(a_) != d[b_]:
                stop(f'{where}: speaker_result.csv {a_}={sp.get(a_)} (row {b_}={d[b_]})')
        for sk in ('spk4', 'spk5'):
            if sp.get(f'acc_{sk}') != f'{k[sk] / int(sub[sk].sum()):.6f}':
                stop(f'{where}: speaker_result.csv acc_{sk} not reproduced')
        ao = one_row(os.path.join(lg, 'attn_ops.csv'), AO_HEAD, where)
        qk_, av_, au_ = (fnum(ao, x, f'{where} attn_ops.csv') for x in ('qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'))
        # Codex BN P1-3: a silent query makes q k^T and A v zero (no bias): finite >= 0, attn_uJ = 0.9 pJ x the adds (6 decimals)
        if ao['n'] != '2264' or min(qk_, av_, au_) < 0 or abs(au_ - (qk_ + av_) * 0.9e-6) > 5e-7 * OUTWARD + 1e-9:
            stop(f'{where}: attn_ops.csv n / values (n {ao["n"]}, adds {qk_} / {av_}, uJ {au_})')
        if qk_ == 0 or av_ == 0:
            FLAGS.append(f'{where}: attention adds q k^T {qk_} / A v {av_} (zero recorded; report only)')
        dpath = os.path.join(lg, 'diag.csv')
        dg = read_csv(dpath, diag_head(c), where)
        if [r['epoch'] for r in dg] != [str(e) for e in range(-1, 50)]:
            stop(f'{where}: diag.csv epochs (want -1..49)')
        for r in dg:
            for kk, v in r.items():
                if kk == 'epoch':
                    continue
                miss = v in ('', 'nan', None)
                named = r['epoch'] == '-1' and (kk.startswith('gnorm_') or kk in ('epoch_s', 'val_acc'))
                if miss and not named:
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk} missing')
                if miss:
                    continue
                try:
                    fv = float(v)
                except ValueError:
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk}={v} is not a number')
                if not math.isfinite(fv):
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk}={v}')
                if kk.startswith(('fr:', 'silent:')) and not 0 <= fv <= 1:
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk}={v} outside [0, 1]')
        for e in range(50):                                   # Codex BN P2-2: the diag validation accuracy = the epoch log (.6g vs .6f)
            if abs(float(dg[e + 1]['val_acc']) - float(bl[e]['val_acc'])) > 1e-6 * OUTWARD:
                stop(f'{where}: diag.csv epoch {e} val_acc {dg[e + 1]["val_acc"]} differs from best_log_0.csv {bl[e]["val_acc"]}')
        ql = [QLCOL] if c == 'Q2' else []
        brow, r0 = dg[int(d['best_epoch']) + 1], dg[0]
        e = dict(spk4=k['spk4'] / int(sub['spk4'].sum()), spk5=k['spk5'] / int(sub['spk5'].sum()),
                 attn_uJ=float(ao['attn_uJ']), qk_adds=float(ao['qk_adds_per_sample']), av_adds=float(ao['av_adds_per_sample']),
                 diag_best={kk: (None if v in ('', 'nan') else float(v)) for kk, v in brow.items() if kk.startswith(('fr:', 'silent:'))},
                 q_norm_start=float(r0['q_norm']), q_norm_best=float(brow['q_norm']))
        if ql:
            e['q_fire_best'], e['q_fire_start'] = float(brow[ql[0]]), float(r0[ql[0]])
        # Codex BN P2-10: the tested weights are checkpoint.pth (the first best speaker-9 validation epoch); best+model.pt = the last epoch
        w = torch.load(ck, map_location='cpu')
        check_sd(w, c, where, 'checkpoint.pth')
        check_sd(torch.load(bm, map_location='cpu'), c, where, 'best+model.pt')
        W = w['data_block.0.ssa.q_linear.weight'].double()
        want_shape = (128, 128) if c == 'Q0' else (128, 512)
        if tuple(W.shape) != want_shape:
            stop(f'{where}: q_linear weight shape {tuple(W.shape)} (want {want_shape})')
        tot = float(W.pow(2).sum())
        if not (math.isfinite(tot) and tot > 0):
            stop(f'{where}: q_linear weight squared sum {tot} (want finite > 0)')
        if c != 'Q0':
            e['branch_share'] = [float(W[:, j * 128:(j + 1) * 128].pow(2).sum()) / tot for j in range(4)]
        ext[(c, s)] = e
        man[f'{c} seed {s}'] = dict(dir=d['dir'], checkpoint_sha256=sha256(ck), best_model_sha256=sha256(bm),
                                    config_sha256=sha256(os.path.join(ms, 'config.pt')), test_probs_sha256=sha256(tpp),
                                    diag_sha256=sha256(dpath))
    return ext, man


# ---------------------------------------------------------------------------------------------------------------- statistics
def rule(d):
    m = sum(d, Fraction(0)) / len(d) if isinstance(d[0], Fraction) else st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= Fraction(1, 2) and pos >= NEED) else 'worse' if (m <= -Fraction(1, 2) and neg >= NEED) else 'no clear difference'
    return m, pos, neg, v


def _bar(ok_acc, ex, corners, name, what):
    b = 'pass' if (ok_acc and ex <= 1.5) else 'below'
    if ok_acc and any((r <= 1.5) != (ex <= 1.5) for r in corners):
        b = 'withheld'
        FLAGS.append(f'{name}: {what} within the energy rounding (ratio {ex:.6f})')
    return b


def cmp_acc(R, a, c):
    """a - c on the exact test accuracy (%p); bar A on mean(E_a) / mean(E_c), bar B on the inverse, every energy moved by half its
    last digit at the corners"""
    d = [Fraction(100 * (R[(a, s)]['_k'] - R[(c, s)]['_k']), 2264) for s in SEEDS]
    m, pos, neg, v = rule(d)
    ea = [float(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    ec = [float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ha = [half(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    hc = [half(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ex = st.mean(ea) / st.mean(ec)
    up = [st.mean([x + sg * y for x, y in zip(ea, ha)]) / st.mean([x - sg * y for x, y in zip(ec, hc)]) for sg in (1, -1)]
    name = f'{a} - {c}'
    bar = _bar(m >= Fraction(1, 10), ex, up, name, 'bar A')
    bar_rev = _bar(-m >= Fraction(1, 10), 1 / ex, [1 / r for r in up], name, 'bar B')
    return dict(name=name, d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m), mean_exact=str(m), pos=pos,
                neg=neg, accuracy_verdict=v, energy_x=ex, energy_x_corners=up, bar=bar, bar_rev=bar_rev)


def cmp_report(R, a, c, key):
    """report-only gap on a 6-decimal field (Codex BN P2-5: per-seed gaps, mean and sign counts only; no verdict)"""
    d = [100 * (float(R[(a, s)][key]) - float(R[(c, s)][key])) for s in SEEDS]
    return dict(name=f'{a} - {c} [{key}]', d=d, mean_d=st.mean(d), pos=sum(x > 0 for x in d), neg=sum(x < 0 for x in d))


def report_acc(R, a, c):
    """report-only accuracy gap (Codex BN P2-5): per-seed gaps, mean, sign counts and the mean energy ratio; no verdict, bar or reading"""
    x = cmp_acc(R, a, c)
    return {k: x[k] for k in ('name', 'd', 'd_exact', 'mean_d', 'mean_exact', 'pos', 'neg', 'energy_x')}


def reading(c):
    """shown / reversed from the accuracy verdict alone; for no clear difference the adoption bars: bar only, reverse bar only, not
    shown, or 'bar withheld' (a bar within the energy rounding; the accuracy verdict stands, Codex BN P1-2)"""
    v = c['accuracy_verdict']
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if 'withheld' in (c['bar'], c['bar_rev']):
        return 'bar withheld'
    return 'bar only' if c['bar'] == 'pass' else 'reverse bar only' if c['bar_rev'] == 'pass' else 'not shown'


def q_activity(ext):
    """Q2 query activity (a low-activity warning, Codex BN P2-7): the query-LIF firing of the tested (best-epoch) weights on the first
    256 validation samples (diag.csv, 6 significant digits) >= QACT in every seed -> 'pass'; else 'low activity' (not a proof of
    silence). It limits the G2 label only; the G2 numbers and every other comparison are unchanged (Codex BN P1-3 / P1-4)"""
    per = {s: ext[('Q2', s)]['q_fire_best'] for s in SEEDS}
    return dict(result='pass' if all(v >= QACT for v in per.values()) else 'low activity', per_seed=per, threshold=QACT,
                start={s: ext[('Q2', s)]['q_fire_start'] for s in SEEDS})


def _label(c, shown, reversed_, none, tail=''):
    v = reading(c)
    lab = shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else
        ' (an adoption bar lies within the energy rounding: bar reading withheld; the accuracy verdict stands)' if v == 'bar withheld'
        else '')
    return lab + tail


def branch_label(g1):
    return _label(g1,
                  f'{SETTING}: in this retrained comparison of two readout configurations, the query read from the 4 branch states (Q1) '
                  'is clearly better than the query read from the soma membrane (Q0), each through a learned projection + BN',
                  f'{SETTING}: the soma-membrane query (Q0) is clearly better than the branch-state query (Q1)',
                  f'{SETTING}: no clear difference between the branch-state query (Q1) and the soma-membrane query (Q0) (not an equivalence)',
                  f"; Q1 reads 4 D values per unit through W1 (+{DPAR['G1']:,} parameters vs W0): input information, projection capacity "
                  f"and the use of the last soma's integration / reset path change together (the last soma is not on Q1's task-loss "
                  f"path); not a test of stage 2 [Q1 - Q0 {g1['mean_d']:+.3f} %p, energy x{g1['energy_x']:.3f}]")


def spike_label(g2, act):
    fire = ' / '.join('n/a' if act['per_seed'][s] is None else f"{100 * act['per_seed'][s]:.2f}" for s in SEEDS)
    tail = (f"; same parameters (the query LIF has none); Q2 query firing at the tested epoch {fire} % (activity {act['result']}) "
            f"[Q1 - Q2 {g2['mean_d']:+.3f} %p, energy x{g2['energy_x']:.3f}, G2 reading {reading(g2)}]")
    if act['result'] != 'pass':
        return (f'G2 label withheld: low Q2 query activity (tested-epoch firing < {100 * QACT:.1f} % in a seed; a low-activity '
                'warning, not a proof of silence); the G2 numbers stand' + tail)
    return _label(g2,
                  f'{SETTING}: the graded branch-state query (Q1) is clearly better than the same query passed through a query LIF (Q2)',
                  f'{SETTING}: in stage 1 (soma kept), adding the query LIF (Q2) gave a clearly higher accuracy than the graded query (Q1)',
                  f'{SETTING}: no clear difference between the graded (Q1) and the spike (Q2) branch-state query (not an equivalence)', tail)


def reference_label(g3, g4):
    return _label(g3,
                  f'{SETTING}: the stage-1 branch-state query model (Q1) is clearly better than the reference F (q = BN(soma membrane))',
                  f'{SETTING}: the reference F is clearly better than the branch-state query model (Q1)',
                  f'{SETTING}: no clear difference between the branch-state query model (Q1) and the reference F',
                  f"; Q0 - F (a learned projection on the soma membrane): {reading(g4)} [{g4['mean_d']:+.3f} %p]; G3 = G1 + G4 seed by "
                  f"seed (not independent evidence); Q1 has +{DPAR['Q1F']:,} parameters vs F [Q1 - F {g3['mean_d']:+.3f} %p, energy "
                  f"x{g3['energy_x']:.3f}]")


def fmt(c):
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f" | {c['energy_x']:.3f}x | {c['bar']} | {c['bar_rev']} | {reading(c)}" if 'energy_x' in c else ' | | | |'
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['accuracy_verdict']}{e} |"


def fmt_rep(c):
    """a report-only row: per-seed gaps, mean, sign counts, energy ratio (no verdict, Codex BN P2-5)"""
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f"{c['energy_x']:.3f}x" if 'energy_x' in c else ''
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {e} |"


REG = (('G1', 'Q1', 'Q0'), ('G2', 'Q1', 'Q2'), ('G3', 'Q1', 'F'), ('G4', 'Q0', 'F'))
REP = (('Q2', 'F'), ('Q1', 'L'), ('Q1', 'D'))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='')
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--npz', default='')
    ap.add_argument('--log_root', default='')
    ap.add_argument('--stored', default=STORED_RAW)
    ap.add_argument('--rows-only', dest='rows_only', action='store_true')
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--gate_raw', default='', help='the stage-1 gate raw.txt: a registered reading re-checks the gate (Codex BN P1-1)')
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--ref', default=os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt'))
    return ap.parse_args(argv)


def build(a):
    """the registered SHD reading (or the rows-only test reading): returns (decision, manifest, markdown lines); writes nothing"""
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if not a.raw:
        stop('--raw is required')
    if not a.rows_only and not (a.npz and a.log_root and a.gate_raw):
        stop('a registered reading needs --npz, --log_root and --gate_raw (--rows-only is for the judge tests only)')
    g = None
    if not a.rows_only:
        with contextlib.redirect_stdout(io.StringIO()):
            g = gate(a.gate_raw, a.ref, a.sha)
    S = load_stored(a.stored)
    N = parse(a.raw, NEWC, a.sha, os.path.basename(a.raw))
    R = {**S, **N}
    ext, man = {}, {}
    if not a.rows_only:
        yte, sub = load_test(a.npz)
        ext, man = artifacts(N, yte, sub, a.log_root)
        if len(man) != len(NEWC) * len(SEEDS):
            stop(f'{len(man)} run folders checked (want {len(NEWC) * len(SEEDS)})')
    C = {}
    for gk, x, y in REG:
        C[gk] = cmp_acc(R, x, y)
        C[gk]['reading'] = reading(C[gk])
    P = {f'{x} - {y}': report_acc(R, x, y) for x, y in REP}
    rep = [cmp_report(R, x, y, k) for _, x, y in REG for k in ('acc_unseen45', 'macro_f1')]
    act = q_activity(ext) if ext else dict(result='not checked (rows only)', per_seed={s: None for s in SEEDS}, threshold=QACT)
    labels = dict(branch_label=branch_label(C['G1']), spike_label=spike_label(C['G2'], act),
                  reference_label=reference_label(C['G3'], C['G4']))
    out = dict(registered_reading=not a.rows_only, sha=a.sha, task='SHD',
               registration=dict(registered=not a.rows_only, gate_passed=g is not None, gate=g, rows=len(N), artifacts=len(man),
                                 raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA, npz_sha256=NPZ_SHA if man else None,
                                 code_checked='no (the joint judge checks the code at the registering commit)'),
               comparisons=C, readings={gk: C[gk]['reading'] for gk in C}, verdicts={gk: C[gk]['accuracy_verdict'] for gk in C},
               report_only=P, report_only_subsets=rep, q2_activity=act, labels=labels, flags=list(FLAGS),
               g3_is_g1_plus_g4=all(Fraction(x) == Fraction(y) + Fraction(z) for x, y, z in
                                    zip(C['G3']['d_exact'], C['G1']['d_exact'], C['G4']['d_exact'])))
    cells = {}
    for c in ('F', 'L', 'D') + NEWC:
        gm = lambda k: st.mean(100 * float(R[(c, s)][k]) for s in SEEDS)
        v = dict(acc=gm('acc'), acc_per_seed=[100 * float(R[(c, s)]['acc']) for s in SEEDS], acc_unseen45=gm('acc_unseen45'),
                 acc_seen_train=gm('acc_seen_train'), macro_f1=gm('macro_f1'),
                 syn_energy_uJ=st.mean(float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS),
                 total_fft_uJ=st.mean(float(R[(c, s)]['total_fft_uJ']) for s in SEEDS),
                 rho_neo=None if c == 'D' else st.mean(float(R[(c, s)]['rho_neo']) for s in SEEDS),
                 rho_hippo=st.mean(float(R[(c, s)]['rho_hippo']) for s in SEEDS),
                 best_epoch=[int(R[(c, s)]['best_epoch']) for s in SEEDS], params=PARAMS[c])
        if ext and c in NEWC:
            v.update(acc_spk4=st.mean(100 * ext[(c, s)]['spk4'] for s in SEEDS), acc_spk5=st.mean(100 * ext[(c, s)]['spk5'] for s in SEEDS),
                     attn_uJ_aux=st.mean(ext[(c, s)]['attn_uJ'] for s in SEEDS),
                     q_norm_best=[ext[(c, s)]['q_norm_best'] for s in SEEDS])
            if c != 'Q0':
                v['branch_share'] = {s: ext[(c, s)]['branch_share'] for s in SEEDS}
        cells[c] = v
    out['cells'] = cells
    mf = dict(sha=a.sha, npz_sha256=NPZ_SHA, raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA, runs=man) if man else None
    L = ['# qa31 SHD judge (dendrite proposal stage 1: query readouts Q0 / Q1 / Q2)', '',
         ('**rows-only check (judge tests): NOT a registered reading**' if a.rows_only else
          f'sha {a.sha}; gate re-checked ({g["rows"]} row, {g["fields"]} fields); artifacts verified ({len(man)} new runs, manifest.json); '
          f'stored qa30 rows sha256 {STORED_RAW_SHA[:12]}; key = official test accuracy (%p); tested weights = checkpoint.pth (the first '
          'best speaker-9 validation epoch)'), '',
         '| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |',
         '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {gk} " + fmt(c)[1:] for gk, c in C.items()]
    L += ['', 'Report only (no verdict, bar or reading; Codex BN P2-5):', '', '| comparison | per seed (%p) | mean | + / - | energy A / B |',
          '|---|---|---|---|---|'] + [fmt_rep(c) for c in P.values()]
    L += ['', '## registered labels', ''] + [f'- {k}: {v}' for k, v in labels.items()]
    L += ['', f"Q2 query activity (low-activity warning at {QACT}): {act['result']}", '',
          '## report only (subsets and macro-F1; no verdict)', '', '| comparison | per seed (%p) | mean | + / - | |', '|---|---|---|---|---|'] \
        + [fmt_rep(c) for c in rep]
    L += ['', '## cells (5-seed means)', '', '| cond | acc % per seed | acc % | speakers 4 / 5 | syn uJ | total uJ | Neocortex firing | '
          'Hippocampus firing | params | best epochs |', '|---|---|---|---|---|---|---|---|---|---|']
    for c, v in cells.items():
        rn = '' if v['rho_neo'] is None else f"{v['rho_neo']:.4f}"
        L.append(f"| {c} | {' / '.join(f'{x:.2f}' for x in v['acc_per_seed'])} | {v['acc']:.2f} | {v['acc_unseen45']:.2f} | "
                 f"{v['syn_energy_uJ']:.1f} | {v['total_fft_uJ']:.1f} | {rn} | "
                 f"{v['rho_hippo']:.4f} | {v['params'][0]} / {v['params'][1]} | {v['best_epoch']} |")
    if ext:
        L += ['', 'W1 branch-block weight shares (tau 4 / 8 / 16 / 32; report only, a weight-size description of the tested weights):']
        for c in ('Q1', 'Q2'):
            for s in SEEDS:
                L.append(f"- {c} seed {s}: " + ' / '.join(f'{x:.3f}' for x in ext[(c, s)]['branch_share']))
    L += ['', 'Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); q k^T and A v are not counted; the query Linear of Q0 / Q1 / Q2 '
          'reads real-valued membranes (MAC).', '', 'flags: ' + ('; '.join(FLAGS) if FLAGS else 'none')]
    return out, mf, L


def main(argv=None):
    a = parse_args(argv)
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if a.precheck:
        S = load_stored(a.stored)
        h = sha256(a.ref)
        if h != REF_SHA:
            stop(f'gate reference {a.ref}: sha256 {h} (want {REF_SHA})')
        manifest()
        print(f'PRECHECK PASS: stored qa30 rows {len(S)} (sha256 {STORED_RAW_SHA[:12]}, sha {STORED_SHA}), gate reference sha256 '
              f'{REF_SHA[:12]}, config manifest {len(manifest()["base"])} base keys')
        return dict(stored=len(S))
    if a.gate:
        return gate(a.raw, a.ref, a.sha)
    if not a.out:
        stop('--out is required')
    out, mf, L = build(a)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, 'decision.json'), 'w'), indent=1, default=str, allow_nan=False)
    if mf:
        json.dump(mf, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, allow_nan=False)
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return out


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)
