"""MODI 2026-12-23 (qa30, part 2; pre-registration draft, revised after Codex plan audit BD). Judge of the SHD external mechanism test
(scripts/qa30_shd_driver.sh, run_shd_qa30.sh, train_shd_qa30.py, shd_feature_baseline_qa30.py).

Protocol: SHD 10 ms x 1 s -> 100 tokens of 700 counts; training = official train without speaker 9 (7,329), validation = speaker 9
(827), checkpoint = best validation accuracy (earlier epoch on ties), the official test (2,264) once. Key = test accuracy (%p).
Seeds 42 / 7 / 2026 / 123 / 1024; no relative position bias (pe 0). This registration has no bias arm (coordinator decision 1).
  F  pop LIF (na) memd query            M  F, memoryless Neocortex (every token alone)      S  F, Neocortex order shuffled
  P  M + learned absolute position      L  F, late additive fusion (q from the current token)  D  Spikformer(DE) (no Neocortex)
accuracy_verdict (per comparison F - C, d_s = acc_F,s - acc_C,s in %p): better = mean >= +0.5 and >= 4 of 5 seeds positive; worse =
mean <= -0.5 and >= 4 of 5 negative; else no clear difference. Every accuracy is an exact count ratio (k / n, recovered and checked),
so the gaps are exact fractions and never sit on a rounding boundary. adoption_bar (separate, BD P2-6): pass = mean >= +0.1 and
mean syops synaptic energy of F over the 5 seeds / the same mean of C <= 1.5; below otherwise; withheld when the bar flips with the
energies moved by half their last printed digit. activity (BD P1-5), for M and for P: pass when rho_neo(C) >= 0.1 x rho_neo(F) in
every seed, also at the rounding corners; withheld when F prints 0 or a corner flips; fail otherwise.
Registered readings and allowed sentences (BD P3-1): order / position label from F - S and F - P ('consistent' only when both are
better AND P passes the activity check; F - P better with P not passing = a numeric comparison only, the consistent label blocked;
one better and the other worse = mixed); coupling label from F - L; memory note F - M interpreted only when M passes; F - D reference.
Feature baseline (coordinator decision 3): F - (order-free feature classifier) per seed, report only (higher / lower / not clear).
Fail-closed (Stop, exit 2) on the rows: any non-RESULT or empty line, duplicate keys, a missing or unexpected condition / seed, a
field set other than the registered one, a fixed value off, a non-finite / out-of-range number, an accuracy that is not a count ratio
or whose speaker subsets do not add up, energy and op fields that do not add up (BD P1-3), a spiking-layer count other than 10 (F
family) / 8 (D), parameter counts other than the registered ones, params_M != params / 1e6, more than one sha or a sha other than
--sha. And, in every registered reading (BD P1-3), on the artifacts of every run: the exact registered folder (log_root / SHD /
yymmdd / parent / base, one distinct folder per (cond, seed)), config.pt with the registered options and their types (cond, seed,
parameter counts, best epoch included), checkpoint.pth and best+model.pt (sha256 into manifest.json), final+result.csv (one row =
the RESULT), best_log_0.csv (epochs 0..49; its first validation maximum = best_epoch), best_epoch.txt, diag.csv (only the named
missing values), test_probs.npz ([2264, 20], finite, rows sum to 1, units 0..2263, labels = the npz) reproducing every accuracy count,
macro-F1 and the speaker-4/5 macro-F1, speaker_result.csv, attn_ops.csv. --rows-only skips the artifacts (judge tests only; the
output says it is not a registered reading).
Gate mode (--gate, BD P1-1): the new rows are exactly {(F, 0, 42), (D, 0, 42)} with epochs 1, the registered field set and the
registered sha, and equal the committed smoke rows (file hash and the 7 keys fixed here) in the 35 fields other than time_s / sha / dir.
usage (classification folder):
  python summarize_qa30_shd.py --raw R --sha S --out O --npz N --log_root L --feat F
  python summarize_qa30_shd.py --gate --raw G --ref results/flif-v1-shd-qa30-smoke/raw.txt --sha S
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
import sys
from fractions import Fraction

SEEDS = ('42', '7', '2026', '123', '1024')
CONDS = ('F', 'M', 'S', 'P', 'L', 'D')
CTRL = ('S', 'P', 'L', 'M', 'D')
NEED = 4
KEYS = ('exp dataset cond pe seed epochs epochs_run acc macro_f1 n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
        'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
        'acc_unseen45 macro_f1_unseen45 n_unseen45 acc_seen_train n_seen_train acc_val_spk n_val_spk best_epoch val_acc_best params '
        'params_used time_s sha dir').split()
FIXED = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', pe='0', epochs='50', epochs_run='50', n='2264', n_unseen45='1840',
             n_seen_train='381', n_val_spk='43')
NVAL = 827
SUBN = dict(unseen45=1840, seen_train=381, val_spk=43)
# registered parameter counts (created / used without the weak decoder), measured from the built models (check_qa30_shd_cmd.sh k4)
PARAMS = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
          'D': (192256, 192256)}
NLAYERS = dict(F=10, M=10, S=10, P=10, L=10, D=8)                  # spiking layers counted by syops (smoke rows)
E_AC, E_MAC = 0.9, 4.6                                             # pJ per op: syn_energy_uJ = 0.9 AC_op_M + 4.6 MAC_op_M
ENERGY = ('syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ')
UNIT = ('acc', 'macro_f1', 'syops_firing_rate', 'rho_hippo', 'acc_unseen45', 'macro_f1_unseen45', 'acc_seen_train', 'acc_val_spk',
        'val_acc_best')
OUTWARD = 1 + 1e-6
NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
# gate (BD P1-1): the committed smoke rows (results/flif-v1-shd-qa30-smoke/raw.txt), their file hash and their 7 keys
REF_SHA = 'a938342727f3936527856a556b13d1f4191603b3220189b27ea351151cbc00bb'
REF_KEYS = {('F', '0', '42'), ('D', '0', '42'), ('M', '0', '42'), ('P', '0', '42'), ('S', '0', '42'), ('L', '0', '42'), ('F', '1', '42')}
GATE_KEYS = {('F', '0', '42'), ('D', '0', '42')}
GATE_SKIP = ('time_s', 'sha', 'dir')
GATE_PARAMS = {(c, '0'): PARAMS[c] for c in CONDS}                  # rows of other conditions are refused by the key set
# registered run folders (config.py names; the smoke folders with epoch 1 -> 50)
PARENT = (r'(\d{6})\+{c}_pe0\+seed{s}\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
          r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+50\+lr\+0\.001\+gating\+attn')
BASE = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1' + x + '_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
        for c, x in dict(F='', M='_nomem', S='_nshuf', P='_nomem_nqpos', L='_nlf').items()}
BASE['D'] = 'seed{s}_rec0_tau2.0_wmfull_ssaT4_nope_nalif_ts1_f0_wdx'
# registered config.pt values and types (an independent copy of the runner's options; BD P1-3)
CFG_COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0,
                  alpha=0.0, tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4,
                  wd_exclude_1d=1, epoch=50, hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False,
                  model='myModel', ssa_pe=0, num_classes=20, num_channels=700, seq_len=100, time_num_layers=2,
                  neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0)
CFG_NEO = dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
               neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
CFG = dict(F=CFG_NEO, M=dict(CFG_NEO, neo_memoryless=True), S=dict(CFG_NEO, neo_shuffle=True),
           P=dict(CFG_NEO, neo_memoryless=True, neo_qpos=1), L=dict(CFG_NEO, neo_late_fuse=1),
           D=dict(hippo_ssa=True, hippo_xattn=False, neo_linrec=0))
# options of other streams that must stay at their defaults: required (present at the base commit) / checked only when present (added
# by a stream merged before qa30, e.g. qa29 --neo_key_neo; absent in the base config.pt)
CFG_DEFAULT = dict(neo_mtq='none')
CFG_DEFAULT_IF_PRESENT = dict(neo_key_neo=0, neo_mcal=0)   # neo_mcal: qa27 M_cal, added by the coordinator at the qa30 integration (12-23)
FLAGS = []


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


def parse(path):
    rows = {}
    for where, ln in lines_of(path, os.path.basename(path)):
        d = check_row(tokens(ln, where), where, FIXED)
        key = (d['cond'], d['seed'])
        if key in rows:
            stop(f'{where}: duplicate {key}')
        rows[key] = d
    for c in CONDS:
        for s in SEEDS:
            if (c, s) not in rows:
                stop(f'{os.path.basename(path)}: ({c}, seed {s}) missing')
    return rows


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


def one_row(p):
    if not os.path.isfile(p):
        stop(f'{p}: missing')
    rows = list(csv.DictReader(open(p)))
    if len(rows) != 1:
        stop(f'{p}: {len(rows)} data rows (want 1)')
    return rows[0]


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


def artifacts(R, yte, sub, log_root):
    import numpy as np
    import torch
    root = os.path.realpath(log_root)
    seen, man, ext = {}, {}, {}
    for (c, s), d in sorted(R.items()):
        where = f'{c} seed {s}'
        rd = os.path.realpath(d['dir'])
        rel = os.path.relpath(rd, root).split(os.sep)
        if len(rel) != 4 or rel[0] != 'SHD' or not os.path.isdir(rd):
            stop(f'{where}: run folder {d["dir"]} is not log_root/SHD/<date>/<parent>/<base>')
        m = re.fullmatch(PARENT.replace('{c}', c).replace('{s}', s), rel[2])
        if not m or m.group(1) != rel[1] or rel[3] != BASE[c].format(s=s):
            stop(f'{where}: folder names {rel[2]} / {rel[3]} differ from the registered ones')
        if rd in seen:
            stop(f'{where}: run folder shared with {seen[rd]}')
        seen[rd] = where
        ms, lg = os.path.join(rd, 'model_state'), os.path.join(rd, 'log')
        cfg = torch.load(os.path.join(ms, 'config.pt'), map_location='cpu')
        want = dict(CFG_COMMON, **CFG[c], seed=int(s), cond=c, model_params=int(d['params']), model_params_used=int(d['params_used']),
                    best_epoch=int(d['best_epoch']))
        bad = {k: (cfg.get(k, '<missing>'), w) for k, w in want.items() if k not in cfg or cfg[k] != w or type(cfg[k]) is not type(w)}
        bad.update({k: (cfg.get(k, '<missing>'), w) for k, w in CFG_DEFAULT.items() if cfg.get(k) != w})
        bad.update({k: (cfg[k], w) for k, w in CFG_DEFAULT_IF_PRESENT.items() if k in cfg and (cfg[k] or 0) != w})
        if bad:
            stop(f'{where}: config.pt differs from the registration: {bad}')
        ck = os.path.join(ms, 'checkpoint.pth')
        if not os.path.isfile(ck) or not os.path.isfile(os.path.join(ms, 'best+model.pt')):
            stop(f'{where}: checkpoint.pth / best+model.pt missing')
        fr = one_row(os.path.join(lg, 'final+result.csv'))
        if fr.get('weights') != 'best':
            stop(f'{where}: final+result.csv weights={fr.get("weights")}')
        common = [k for k in KEYS if k in fr]
        if len(common) < 17 or any(fr[k] != d[k] for k in common):
            stop(f'{where}: final+result.csv differs from the RESULT row in {[k for k in common if fr[k] != d[k]][:6]}')
        bl = list(csv.DictReader(open(os.path.join(lg, 'best_log_0.csv'))))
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
        sp = one_row(os.path.join(lg, 'speaker_result.csv'))
        for a_, b_ in (('acc_all', 'acc'), ('n_all', 'n'), ('macro_f1_all', 'macro_f1'), ('acc_unseen45', 'acc_unseen45'),
                       ('macro_f1_unseen45', 'macro_f1_unseen45'), ('n_unseen45', 'n_unseen45'), ('acc_seen_train', 'acc_seen_train'),
                       ('n_seen_train', 'n_seen_train'), ('acc_val_spk', 'acc_val_spk'), ('n_val_spk', 'n_val_spk')):
            if sp.get(a_) != d[b_]:
                stop(f'{where}: speaker_result.csv {a_}={sp.get(a_)} (row {b_}={d[b_]})')
        for sk in ('spk4', 'spk5'):
            if sp.get(f'acc_{sk}') != f'{k[sk] / int(sub[sk].sum()):.6f}':
                stop(f'{where}: speaker_result.csv acc_{sk} not reproduced')
        ao = one_row(os.path.join(lg, 'attn_ops.csv'))
        if ao.get('n') != '2264' or not all(fnum(ao, x, f'{where} attn_ops.csv') > 0 for x in ('qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ')):
            stop(f'{where}: attn_ops.csv n / values')
        dg = list(csv.DictReader(open(os.path.join(lg, 'diag.csv'))))
        if [r.get('epoch') for r in dg] != [str(e) for e in range(-1, 50)]:
            stop(f'{where}: diag.csv epochs (want -1..49)')
        for r in dg:
            for kk, v in r.items():
                if kk == 'epoch':
                    continue
                miss = v in ('', 'nan', None)
                named = (r['epoch'] == '-1' and (kk.startswith('gnorm_') or kk in ('epoch_s', 'val_acc'))) or (c == 'D' and kk == 'q_norm')
                if miss and not named:
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk} missing')
                if not miss and not math.isfinite(float(v)):
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk}={v}')
        if (c == 'D') != (not any(kk.startswith('silent:') for kk in dg[0])):
            stop(f'{where}: diag.csv silent-unit columns (exactly the Neocortex conditions)')
        brow, r0 = dg[int(d['best_epoch']) + 1], dg[0]
        e = dict(spk4=k['spk4'] / int(sub['spk4'].sum()), spk5=k['spk5'] / int(sub['spk5'].sum()),
                 attn_uJ=float(ao['attn_uJ']), qk_adds=float(ao['qk_adds_per_sample']), av_adds=float(ao['av_adds_per_sample']),
                 diag_best={kk: (None if v in ('', 'nan') else float(v)) for kk, v in brow.items() if kk.startswith(('fr:', 'silent:'))},
                 q_norm_start=None if r0['q_norm'] in ('', 'nan') else float(r0['q_norm']),
                 q_norm_best=None if brow['q_norm'] in ('', 'nan') else float(brow['q_norm']))
        if c == 'P':
            w = torch.load(ck, map_location='cpu')
            if 'neo_qpos_table' not in w or tuple(w['neo_qpos_table'].shape) != (100, 1, 1, 128):
                stop(f'{where}: checkpoint has no position table [100, 1, 1, 128]')
            e['qpos_table_norm'] = float(w['neo_qpos_table'].double().norm())
        ext[(c, s)] = e
        man[f'{c} seed {s}'] = dict(dir=d['dir'], checkpoint_sha256=sha256(ck), config_sha256=sha256(os.path.join(ms, 'config.pt')),
                                    test_probs_sha256=sha256(tpp))
    return ext, man


# ---------------------------------------------------------------------------------------------------------------- statistics
def rule(d):
    m = sum(d, Fraction(0)) / len(d) if isinstance(d[0], Fraction) else st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= Fraction(1, 2) and pos >= NEED) else 'worse' if (m <= -Fraction(1, 2) and neg >= NEED) else 'no clear difference'
    return m, pos, neg, v


def cmp_acc(R, a, c):
    """a - c on the exact test accuracy (%p); adoption bar on mean(E_a) / mean(E_c) with every energy moved by half its last digit"""
    d = [Fraction(100 * (R[(a, s)]['_k'] - R[(c, s)]['_k']), 2264) for s in SEEDS]
    m, pos, neg, v = rule(d)
    ea = [float(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    ec = [float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ha = [half(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    hc = [half(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ex = st.mean(ea) / st.mean(ec)
    acc_ok = m >= Fraction(1, 10)
    bar = 'pass' if (acc_ok and ex <= 1.5) else 'below'
    corners = [st.mean([x + sg * y for x, y in zip(ea, ha)]) / st.mean([x - sg * y for x, y in zip(ec, hc)]) for sg in (1, -1)]
    if acc_ok and any((r <= 1.5) != (ex <= 1.5) for r in corners):
        bar = 'withheld'
        FLAGS.append(f'{a} - {c}: adoption bar within the energy rounding (ratio {ex:.6f})')
    return dict(name=f'{a} - {c}', d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m), mean_exact=str(m), pos=pos,
                neg=neg, accuracy_verdict=v, energy_x=ex, energy_x_corners=corners, adoption_bar=bar)


def cmp_report(R, a, c, key):
    """report-only gap on a 6-decimal field, 4 corners (the two values moved independently by half their last digit)"""
    d = [100 * (float(R[(a, s)][key]) - float(R[(c, s)][key])) for s in SEEDS]
    ha = [100 * half(R[(a, s)][key]) for s in SEEDS]
    hc = [100 * half(R[(c, s)][key]) for s in SEEDS]
    m, pos, neg, v = rule(d)
    alt = [rule([x + sa * y - sc * z for x, y, z in zip(d, ha, hc)])[3] for sa, sc in itertools.product((1, -1), (1, -1))]
    return dict(name=f'{a} - {c} [{key}]', d=d, mean_d=m, pos=pos, neg=neg,
                accuracy_verdict=v if all(x == v for x in alt) else 'withheld (rounding)')


def reading(c):
    """the accuracy reading; the adoption bar is shown beside it and never withholds a settled accuracy verdict (BD P2-6)"""
    v = c['accuracy_verdict']
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    return {'pass': 'not shown (adoption bar passed)', 'withheld': 'not shown (adoption bar withheld)'}.get(c['adoption_bar'], 'not shown')


def activity(R, c):
    """rho_neo(c) >= 0.1 x rho_neo(F) per seed, nominal and at the two rounding corners; F printed as 0 -> withheld"""
    per, res = [], []
    for s in SEEDS:
        rc, rf = R[(c, s)]['rho_neo'], R[('F', s)]['rho_neo']
        x, f, hx, hf = float(rc), float(rf), half(rc), half(rf)
        if f <= hf:
            r = 'withheld (F silent)'
        else:
            nom = x >= 0.1 * f
            cor = [(x - hx) >= 0.1 * (f + hf), (x + hx) >= 0.1 * (f - hf)]
            r = ('pass' if nom else 'fail') if all(k == nom for k in cor) else 'withheld (rounding)'
        per.append(dict(seed=s, rho_neo=x, rho_neo_F=f, ratio=(x / f if f > 0 else None), result=r))
        res.append(r)
    out = 'fail' if 'fail' in res else 'pass' if all(r == 'pass' for r in res) else 'withheld'
    if out == 'withheld':
        FLAGS.append(f'activity {c}: withheld')
    return dict(cond=c, result=out, per_seed=per)


def labels(C, act):
    s, p, l, m = C['F - S'], C['F - P'], C['F - L'], C['F - M']
    sv, pv, pa = s['accuracy_verdict'], p['accuracy_verdict'], act['P']['result']
    p_num = f'F - P better as a number only (P activity {pa})'
    if {sv, pv} == {'better', 'worse'}:
        op = 'mixed: one of F - S / F - P is better and the other worse'
    elif sv == pv == 'better':
        op = 'consistent: accuracy gain against both registered order / position controls' if pa == 'pass' else \
            f'F - S better; {p_num}: the consistent label is blocked'
    elif sv == 'better':
        op = 'partial: only F - S (order shuffle) better' + ('; F - P reversed' if pv == 'worse' else '')
    elif pv == 'better':
        op = 'partial: only F - P (position only) better' + ('' if pa == 'pass' else f'; {p_num}')
    elif 'worse' in (sv, pv):
        op = 'reversed: ' + ', '.join(x['name'] for x in (s, p) if x['accuracy_verdict'] == 'worse') + ' clearly below the control'
    else:
        op = 'not shown'
    cp = {'better': 'shown: the direct membrane query was above the registered late fusion',
          'worse': 'reversed: the registered late fusion was clearly above'}.get(l['accuracy_verdict'],
                                                                                 'not shown: an accuracy advantage of the query coupling is not shown')
    ma = act['M']['result']
    mn = f'F - M {reading(m)} (M passes the activity check)' if ma == 'pass' else \
        f'F - M {reading(m)}: reported, not interpreted alone (M activity {ma})'
    return dict(order_position=op, coupling=cp, memory_note=mn, reference_D=f'F - D {reading(C["F - D"])}')


SENTENCES = {   # BD P3-1: the only allowed sentences (the registration's Korean wording)
    'F - S': '정상 순서로 학습한 F가 지정된 shuffle 대조보다 높았다.',
    'F - P': 'F가 학습 절대 위치를 더한 memoryless 대조보다 높았다.',
    'both': '지정한 두 순서·위치 대조에 대해 일관된 정확도 이득이 있었다.',
    'F - L': '직접 membrane query 방식이 등록한 late fusion 방식보다 높았다.',
    'F - M': '해당 순서 불변 대조(memoryless M)보다 높았다.',
    'F - D': '해당 순서 불변 대조(Spikformer(DE) D)보다 높았다.'}
FORBIDDEN = ('시간 기억이 SHD를 푼다', '정확한 과거 정보를 검색한다', '학습된 F가 순서 정보를 사용함을 입증했다', 'SpikeWeave보다 낫다')


def allowed(C, act):
    out = []
    pa = act['P']['result'] == 'pass'
    if C['F - S']['accuracy_verdict'] == 'better':
        out.append(SENTENCES['F - S'])
    if C['F - P']['accuracy_verdict'] == 'better' and pa:
        out.append(SENTENCES['F - P'])
    if C['F - S']['accuracy_verdict'] == C['F - P']['accuracy_verdict'] == 'better' and pa:
        out.append(SENTENCES['both'])
    if C['F - L']['accuracy_verdict'] == 'better':
        out.append(SENTENCES['F - L'])
    if C['F - M']['accuracy_verdict'] == 'better':
        ma = act['M']['result']
        out.append(SENTENCES['F - M'] + ('' if ma == 'pass' else f' (M 활성 검사 {ma}: 기억 기여로 해석하지 않는 수치 비교)'))
    if C['F - D']['accuracy_verdict'] == 'better':
        out.append(SENTENCES['F - D'])
    return out


def feature_cmp(R, path, sha, yte, sub):
    import numpy as np
    ln = lines_of(path, 'feat')
    if len(ln) != 1 or not ln[0][1].startswith('RESULT exp=nsmt_flif_v1_shd_qa30_feat '):
        stop(f'{path}: want exactly one feature-baseline RESULT line')
    kv = [x.split('=', 1) for x in ln[0][1].split()[1:]]
    d = dict(kv)
    want = dict(dataset='SHD', model='logreg', C='1.0', features='704', n='2264', n_unseen45='1840', n_seen_train='381', n_val_spk='43',
                converged='1', sha=sha)
    if len(d) != len(kv) or any(d.get(k) != v for k, v in want.items()):
        stop(f'{path}: fixed fields {[(k, d.get(k)) for k, v in want.items() if d.get(k) != v]}')
    kb = count(d, 'acc', 2264, 'feature baseline')
    z = np.load(os.path.join(os.path.dirname(path), 'feature_test_probs.npz'))
    P, Y, U = z['P'], z['Y'], z['units']
    if P.shape != (2264, 20) or not np.isfinite(P).all() or not np.array_equal(Y, yte) or not np.array_equal(U, np.arange(2264)):
        stop('feature_test_probs.npz shape / finiteness / labels / units')
    p = P.argmax(1)
    if int((p == Y).sum()) != kb or abs(macro_f1(Y, p) - float(d['macro_f1'])) > 5e-7 * OUTWARD:
        stop('feature baseline accuracy / macro-F1 not reproduced from feature_test_probs.npz')
    for n_, mm in sub.items():
        if d.get(f'acc_{n_}') != f'{(p[mm] == Y[mm]).mean():.6f}':
            stop(f'feature baseline acc_{n_} not reproduced')
    diff = [Fraction(100 * (R[('F', s)]['_k'] - kb), 2264) for s in SEEDS]
    m, pos, neg, v = rule(diff)
    lab = {'better': 'higher', 'worse': 'lower'}.get(v, 'not clear')
    sent = {'higher': 'F가 순서 정보를 쓰지 않는 단순 특징 분류기보다 높았다.',
            'lower': 'F가 순서 정보를 쓰지 않는 단순 특징 분류기보다 낮았다.',
            'not clear': 'F와 순서 정보를 쓰지 않는 단순 특징 분류기의 차이는 뚜렷하지 않았다.'}[lab]
    return dict(acc=float(d['acc']), acc_unseen45=float(d['acc_unseen45']), acc_seen_train=float(d['acc_seen_train']),
                acc_val_spk=float(d['acc_val_spk']), acc_spk4=float(d['acc_spk4']), acc_spk5=float(d['acc_spk5']),
                d=[float(x) for x in diff], mean_d=float(m), pos=pos, neg=neg, label=lab, sentence=sent, note='report only, no verdict')


def fmt(c):
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f" | {c['energy_x']:.3f}x | {c['adoption_bar']}" if 'energy_x' in c else ' | | '
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['accuracy_verdict']}{e} |"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--npz', default='')
    ap.add_argument('--log_root', default='')
    ap.add_argument('--feat', default='')
    ap.add_argument('--rows-only', dest='rows_only', action='store_true')
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--ref', default='')
    a = ap.parse_args(argv)
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if a.gate:
        return gate(a.raw, a.ref, a.sha)
    if not a.out:
        stop('--out is required')
    if not a.rows_only and not (a.npz and a.log_root and a.feat):
        stop('a registered reading needs --npz, --log_root and --feat (--rows-only is for the judge tests only)')
    R = parse(a.raw)
    shas = {d['sha'] for d in R.values()}
    if shas != {a.sha}:
        stop(f'sha {sorted(shas)} (want exactly {a.sha})')
    ext, man = {}, {}
    if not a.rows_only:
        yte, sub = load_test(a.npz)
        ext, man = artifacts(R, yte, sub, a.log_root)
    C = {}
    for c in CTRL:
        x = cmp_acc(R, 'F', c)
        x['reading'] = reading(x)
        C[x['name']] = x
    rep = [cmp_report(R, 'F', c, k) for c in CTRL for k in ('acc_unseen45', 'macro_f1')]
    act = {c: activity(R, c) for c in ('M', 'P')}
    out = dict(registered_reading=not a.rows_only, sha=a.sha, comparisons=C, report_only=rep, activity=act, labels=labels(C, act),
               allowed_sentences=allowed(C, act), forbidden_sentences=list(FORBIDDEN), flags=FLAGS)
    if not a.rows_only:
        out['feature_baseline'] = feature_cmp(R, a.feat, a.sha, yte, sub)
    cells = {}
    for c in CONDS:
        g = lambda k: st.mean(100 * float(R[(c, s)][k]) for s in SEEDS)
        v = dict(acc=g('acc'), acc_unseen45=g('acc_unseen45'), acc_seen_train=g('acc_seen_train'), acc_val_spk_descriptive=g('acc_val_spk'),
                 macro_f1=g('macro_f1'), syn_energy_uJ=st.mean(float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS),
                 neuron_model_fft_uJ=st.mean(float(R[(c, s)]['neuron_model_fft_uJ']) for s in SEEDS),
                 total_fft_uJ=st.mean(float(R[(c, s)]['total_fft_uJ']) for s in SEEDS),
                 rho_neo=None if c == 'D' else st.mean(float(R[(c, s)]['rho_neo']) for s in SEEDS),
                 best_epoch=[int(R[(c, s)]['best_epoch']) for s in SEEDS])
        if ext:
            aj = st.mean(ext[(c, s)]['attn_uJ'] for s in SEEDS)
            v.update(acc_spk4=st.mean(100 * ext[(c, s)]['spk4'] for s in SEEDS), acc_spk5=st.mean(100 * ext[(c, s)]['spk5'] for s in SEEDS),
                     attn_uJ_aux=aj, total_fft_plus_attn_uJ_aux=v['total_fft_uJ'] + aj,
                     per_seed={s: {k: ext[(c, s)][k] for k in ('diag_best', 'q_norm_start', 'q_norm_best', 'spk4', 'spk5')} for s in SEEDS})
            if c == 'P':
                v['qpos_table_norm'] = [ext[(c, s)]['qpos_table_norm'] for s in SEEDS]
        cells[c] = v
    out['cells'] = cells
    if man:
        out['speaker9_test'] = dict(n=int(sub['val_spk'].sum()), classes_present=sorted(set(yte[sub['val_spk']].tolist())),
                                    note='descriptive only (43 samples; class 16 absent)')
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, 'decision.json'), 'w'), indent=1, default=str)
    if man:
        json.dump(dict(sha=a.sha, npz_sha256=NPZ_SHA, raw_sha256=sha256(a.raw), feat_sha256=sha256(a.feat), runs=man),
                  open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    L = ['# qa30 SHD judge', '', ('**rows-only check (judge tests): NOT a registered reading**' if a.rows_only else
         f'sha {a.sha}; artifacts verified ({len(man)} runs, manifest.json); key = official test accuracy (%p); checkpoint = best '
         f'speaker-9 validation accuracy'), '',
         '| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy F / C (5-seed means) | adoption bar |', '|---|---|---|---|---|---|---|']
    L += [fmt(c) for c in C.values()]
    L += ['', '## registered readings', ''] + [f'- {k}: {v}' for k, v in out['labels'].items()]
    L += ['', '## allowed sentences (BD P3-1)', ''] + ([f'- {x}' for x in out['allowed_sentences']] or ['- (none)'])
    L += ['', '## activity: rho_neo(C) >= 0.1 x rho_neo(F) in every seed, rounding corners', '']
    L += [f"- {c}: {v['result']} (" + ', '.join(f"{r['seed']} {r['rho_neo']:.6f} / {r['rho_neo_F']:.6f} {r['result']}" for r in v['per_seed']) + ')'
          for c, v in act.items()]
    if 'feature_baseline' in out:
        fb = out['feature_baseline']
        L += ['', '## feature baseline (report only, no verdict)', '', f"- baseline acc {100 * fb['acc']:.2f} %; F - baseline per seed "
              + ' / '.join(f'{x:+.2f}' for x in fb['d']) + f" (mean {fb['mean_d']:+.3f}, {fb['pos']} / {fb['neg']}): {fb['label']} -- {fb['sentence']}"]
    L += ['', '## report only (4-corner rounding)', '', '| comparison | per seed (%p) | mean | + / - | verdict | | |', '|---|---|---|---|---|---|---|']
    L += [fmt(c) for c in rep]
    L += ['', '## cells (5-seed means)', '', '| cond | acc % | speakers 4 / 5 | 4 | 5 | training speakers | speaker 9 (43, descriptive) | syn uJ '
          '| total uJ | + attention (aux) uJ | Neocortex firing | best epochs |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c, v in cells.items():
        f_ = lambda k, f='{:.2f}': (f.format(v[k]) if v.get(k) is not None else '')
        L.append(f"| {c} | {f_('acc')} | {f_('acc_unseen45')} | {f_('acc_spk4')} | {f_('acc_spk5')} | {f_('acc_seen_train')} "
                 f"| {f_('acc_val_spk_descriptive')} | {f_('syn_energy_uJ', '{:.1f}')} | {f_('total_fft_uJ', '{:.1f}')} "
                 f"| {f_('total_fft_plus_attn_uJ_aux', '{:.1f}')} | {f_('rho_neo', '{:.4f}')} | {v['best_epoch']} |")
    L += ['', 'Energy (BD P2-7): the adoption ratio is the 5-seed mean syops synaptic energy of F over that of C (0.9 pJ AC, 4.6 pJ MAC). '
          'syops does not count q k^T and A v; the aux column adds them from attn_ops.csv (additions x 0.9 pJ) and is not an inference-energy '
          'claim. rho_neo = the element-weighted mean firing of the Neocortex neurons (FiringRateRecorder).',
          '', 'flags: ' + ('; '.join(FLAGS) if FLAGS else 'none')]
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return out


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)
