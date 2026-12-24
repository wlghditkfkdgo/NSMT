"""MODI 2026-12-24 (qa33 / E35; pre-registered in docs/MODI_PROJECT_LOG.md). MIT-BIH judge of the qa33 pool (scripts/qa33_driver.sh,
run_mitbih4.sh; user decision 12-24 ~10:4x). Parts A (hippocampus repetitions T_h 1 / 2) and K (keys from the Neocortex membrane =
qa32 on MIT-BIH). Registration constants: qa33_reg.py. Helpers follow summarize_qa31_mitbih.py (strict RESULT rows, content hashes of
the stored rows, exact folder names, config.pt = the manifest, state-dict signatures, exact 4-corner rounding) and summarize_qa32_shd.py
(registered reading, cost label, weight list); the SHD judge is summarize_qa33_shd.py, the joint table summarize_qa33.py.

Stored protocol (VAL=0; key f1 = last-epoch test macro-F1, 6 decimals; 11 tokens = patch 32 / stride 16; no relative position bias;
30 epochs; seeds 42 / 7 / 2026 / 123 / 1024):
  F4   rd_pop_lif_memd (pop LIF (na) memd query, T_h 4)        stored: flif-v1-mitbih-rd (ebcf18399; 42 7 2026) + qa15t (6de61f99b)
  D4   spkall_lif (Spikformer(DE), T_h 4; aux loss alpha 0.1)   stored: flif-v1-mitbih-r1 (546d16ba5; 42 7 2026) + qa15t (6de61f99b)
  F1 F2 D1 D2  HT=1|2 (--hippo_T 1 / 2; RESULT token ht=<T> after asm, before lpad; folder tag _ht<T>, xaT / ssaT<T>)         new
  Km   rd_pop_lif_memd_nkm (--neo_key_mem graded: keys = BN(k_linear(the soma membrane the query reads)) once per token, copied)   new
  Kms  rd_pop_lif_memd_nkms (--neo_key_mem lif: the same current through the key LIF over the T_h copies; spikes)                new
  spkall_lif trains with the runner's aux loss alpha 0.1 (RESULT aux=0.1), as the stored D rows: a fixed value, checked.
Registered comparisons (qa33_reg.MIT_CMP + qa33_reg.CMP_AUX; d_s = 100 (f1_A,s - f1_B,s) %p, exact Fractions of the printed values):
  pair  A1 F4 - F1, A2 F4 - F2, A3 D4 - D1, A4 D4 - D2, A5 F1 - D1, A6 F2 - D2, H1 F4 - Km, H2 Km - Kms, H3 F4 - Kms
  pair  A9 F2 - F1, A10 D2 - D1 (Codex BV P2: the direct comparison of the two shortened settings; reading only, no label; a T_h 2
        advantage is read from A9 only, never from the A1 and A2 verdicts)
  inter A7 (F1 - D1) - (F4 - D4), A8 (F2 - D2) - (F4 - D4): the 5-seed verdict only (no bar, no energy, no reading beyond shown /
        reversed / not shown)
Rule: better / worse = |mean| >= 0.5 %p and >= 4 of 5 seeds of that sign (a zero gap counts for neither), else no clear difference;
bar A = mean >= +0.1 %p and E_A / E_B <= 1.5, bar B (reverse) = mean <= -0.1 %p and E_B / E_A <= 1.5 (E = mean syn_energy_uJ, 2
decimals; syops synaptic energy, attention matmuls not counted). Rounding: each printed value lies within half a unit of its last
digit; pair: 4 corners (all d moved together by the F1 bound x two energies moved apart by theirs), inter: 2 corners (all d moved by
the bound of four F1 values); a comparison whose verdict or a bar differs at any corner is 'withheld'.
One effective verdict (Codex BV P1-7; effective()): the nominal verdict and bars are kept under 'nominal'; for a withheld comparison
the effective verdict, both bars and the reading are 'withheld', and that one effective result is what the table, decision.json
(verdict / status / bar / bar_rev / reading / verdicts / readings), every label text and the joint prediction scoring use. (The SHD
judge differs on purpose: exact counts never put its accuracy verdict on a rounding boundary; there only a bar at an energy corner
is 'withheld' and the accuracy verdict stands.)
Readings: shown, reversed, bar only, reverse bar only, not shown, withheld.
Registered labels (only in a registered reading: --sha = the tag commit = HEAD, tracked code clean, code = BASE_SHA + the registered
change; artifacts, gates and the weight list checked):
  rep_label (A1 = F4 - F1): shown -> "repetition helps F at the 5-seed rule"; reversed -> T_h 1 clearly above T_h 4; otherwise no
     clear difference (bar reading named) / withheld; A2 / A3 / A4 beside.
  th1_cost_label / th2_cost_label (A1 / A2, the qa32 cost-label rule with roles swapped): supported iff A1 (A2) is not withheld, its
     verdict is not 'better', E(F1) / E(F4) (E(F2) / E(F4)) < 1 at the ratio and at both energy corners, and the MAC scope holds:
     every F1 (F2) run (5) has final+result.csv MACop = qa33_reg.MIT_MAC_M['F1'] ('F2') AND the F4 reproduction-gate run (seed 42,
     suite flif-v1-mitbih-qa33-repro, = the stored seed-42 row in every RESULT field) has MACop = MIT_MAC_M['F4'] (0.92); the stored F4
     rows of seeds 7 / 2026 / 123 / 1024 carry no MAC field and their folders are not read by this judge (Codex BV P1-8: scope stated,
     not 'every row'). The text carries the mean, the seed signs, the reading and both bars. Never an equivalence or non-inferiority
     claim.
  split_label (A7): shown -> supported; reversed -> against; withheld -> withheld; else not shown; A5 / A8 beside.
     (Codex BU P2-6: 'supported' = F kept a larger advantage over D with fewer repetitions; never read as repetitions being
     needed by F or as a functional split of the pathways; A1 only compares F at T_h 4 and 1 under this protocol.)
  cost_label (H1 = F4 - Km): supported iff H1 is not withheld, not 'worse', E(F4) / E(Km) < 1 at the ratio and both corners, and every
     Km AND every Kms run (10, as qa32 checked both) has MACop = qa33_reg.MIT_MAC_M['Km'] = ['Kms'] (2.52); otherwise as above ('not
     supported (accuracy)' = K_m clearly more accurate).
  Order when several conditions fail (all cost labels, Codex BV P1-8): 'withheld (rounding boundary)' -> 'not supported (accuracy)' ->
     'withheld (MAC count)' -> 'not supported (cost)' / 'withheld (cost)'.
  key_label (H2 = Km - Kms) and reference_label (H3 = F4 - Kms) need the K_ms key activity pass: the key-LIF test firing (rho of
     data_block.0.ssa.k_lif.neuron over the whole test set with the tested weights) >= qa33_reg.KEY_LIF_MIN in every seed in BOTH
     sources: log/neuron_energy.csv (written by the training run) and the re-evaluation json (reeval_qa33_mitbih.py, the same
     energy.FiringRateRecorder definition rho = spikes / elements over all forward calls, recomputed from the hashed weights); the two
     must agree within qa33_reg.RHO_TOL; otherwise both labels are withheld (the numbers stand; not a proof of silence). H2 compares
     two separately trained models whose key current is produced the same way (not a numerically identical current).
Report only (no verdict): energy ratio of every new condition to its twin (F1 F2 Km Kms / F4, D1 D2 / D4; with the two energy
corners); rho_hippo / rho_neo; MAC counts; the K_m / K_ms key-LIF test firing; per-seed tables in seed order; seed concentration of
H2 and H3 = (d_123 + d_1024) / sum_s d_s (seeds fixed before the results, as observed in qa32; NA when the sum is 0; it can exceed
100 % or be negative when signs cancel; a 'largest two seeds' statistic would be exploratory and is not computed).
Reproduction gates (stage 1): rd_pop_lif_memd and spkall_lif seed 42, 30 epochs, suite flif-v1-mitbih-qa33-repro, each = its stored
seed-42 row in every field but time_s / sha / dir; their run folders checked like the new runs (config = the manifest gate entry).
Fail-closed (Stop, exit 1 'STOP: ...'): every raw.txt line a RESULT line of unique key=value tokens; every new row exactly one
registered condition (cond, ht and the fixed protocol tokens; no other option token), the registered field set in the registered order,
the fixed values (aux 0 / 0.1 by family, alpha 0.5 = the runner's ALPHA token, lr_final 0, n_test 32833, wdx 1, pe 0), metrics in
range, the row arithmetic (Codex BV P1-2, within the printed rounding: f1 = mean(f1_0..f1_4) and average_acc = sensitivity =
mean(acc0..acc4), each to half a unit of every printed value + 2^-22 for the float32 metric arithmetic; total_fft_uJ -
neuron_model_fft_uJ = total_direct_uJ - neuron_model_direct_uJ = syn_energy_uJ to the halves of the three printed values), the
registered parameter count, the registered sha, seeds once each, the exact folder name inside its suite (a real folder);
the stored rows pass the same checks and equal their registered content hashes (STORED_HASH); config.pt = the manifest
(qa33_mitbih_config_manifest.json, sha256 registered) + a hand-written subset + run-specific keys; best+model.pt = the registered
state-dict signature of the condition (KEYSIG) with the fixed hippocampus LIF buffers (tau 2, b = 1 x T_h), finite values;
best_log_0.csv epochs 0..29, every value finite, its last row = the RESULT test values; final+result.csv (registered header) = the
RESULT values, ACop / MACop as "<x.xx> M Ops" and syn_energy_uJ = 0.9 ACop + 4.6 MACop (uJ) within the halves of the three printed
values; neuron_energy.csv (registered header and modules); every file of a run read once (the bytes parsed are the bytes hashed);
DATA (--data; Codex BV P1-3): the manifest root_path = qa33_reg.MIT_DATA, a real folder, both CSV files real with the registered
sha256 (qa33_reg.MIT_CSV_SHA), no write bit on the files, the folder or its parent (the read-only snapshot); the re-evaluation json
(--reeval; Codex BV P1-1): written by reeval_qa33_mitbih.py at the registering commit on the same DATA, it lists exactly the 32 judged
runs with the sha256 of the config.pt / best+model.pt / final+result.csv / neuron_energy.csv bytes it evaluated / compared (= the
hashes this judge read = the weight list), its macro-F1 and per-class F1 within qa33_reg.F1_TOL of the RESULT row, its key-LIF rho
within qa33_reg.RHO_TOL of neuron_energy.csv; the weight list (--weights): 329 files = every .pt / .pth and run_hashes.sha256 of the
two SHD suites, every .pt / .pth, best_log_0.csv, final+result.csv and neuron_energy.csv of the two MIT-BIH suites, and
results/flif-v1-qa33-mitbih-reeval.json, each with its sha256; the 32 MIT-BIH runs' 160 files = exactly the files this judge read,
with the hashes it read.
usage (classification folder): python summarize_qa33_mitbih.py --sha S --out O --weights W --data DATA --reeval R
  python summarize_qa33_mitbih.py --sha S --precheck [--data DATA] | --gate-only
  [--no-artifacts] [--no-code-check]   (the last two: tests only, no label)
"""
import argparse
import hashlib
import io
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa33_reg as REG  # noqa: E402

S3 = ('42', '7', '2026')
N2 = ('123', '1024')
S5 = REG.SEEDS
assert S5 == S3 + N2
NEED = REG.NEED
POP, SPK = 'rd_pop_lif_memd', 'spkall_lif'
NEWC = tuple(REG.MIT_NEW)                                          # F1 F2 D1 D2 Km Kms
STOREDC = ('F4', 'D4')
# label -> (family, cond token, T_h, neo_key_mem)
PROP = {'F4': ('F', POP, 4, 'none'), 'D4': ('D', SPK, 4, 'none')}
for _c, (_t, _h) in REG.MIT_NEW.items():
    PROP[_c] = ('D' if _t == SPK else 'F', _t, int(_h) if _h else 4,
                {'rd_pop_lif_memd_nkm': 'graded', 'rd_pop_lif_memd_nkms': 'lif'}.get(_t, 'none'))
BASE_SHA, TAG = REG.BASE_SHA, REG.TAG
GM, ST = REG.MIT_GATE, REG.MIT_MAIN
SUITES = (REG.SHD_GATE, REG.SHD_MAIN, REG.MIT_GATE, REG.MIT_MAIN)
OUTN = REG.OUT_MIT
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm', 'val_f1')
DEC = {'f1': 6, 'syn_energy_uJ': 2}                       # printed decimals of the two judged values (exact)
TRAIN_CHANGED, NONTRAIN, TRAIN_BLOBS = REG.TRAIN_CHANGED, REG.NONTRAIN, REG.TRAIN_BLOBS
# sha256 of the sorted "key:shape:dtype" lines of best+model.pt (the 1-epoch smoke runs at the registering code,
# log/scratch-qa33-smoke-m; F4 = the qa31 registered F signature = the stored F seed 42 checkpoint, D4 = the stored r1 D seed 42
# checkpoint): T_h changes the length of the hippocampus LIF buffers b; K_m / K_ms reuse every F tensor (signature = F4's; config.pt
# and the folder tell them apart)
KEYSIG = {'F4': '7507cb5d5febaa53bec169db8dd753151b7929cca7160de45209bd99e5a8153b',
          'F1': '6e2b98d733d34cb1d570cf37fc999452e60b2846036a357801707afa3ca4c9d5',
          'F2': '452702819869169853d7292321f6d444c8c260110c1b063887db035dc1373e3f',
          'Km': '7507cb5d5febaa53bec169db8dd753151b7929cca7160de45209bd99e5a8153b',
          'Kms': '7507cb5d5febaa53bec169db8dd753151b7929cca7160de45209bd99e5a8153b',
          'D4': '97e4deaadb0bc909325220afdc82b300e534ee576fcd5b72763a331d0cdb8cf2',
          'D1': '2c06fdf54d273889f643e0e1d55968c3fd50e85bc8f24019ab11fcd45c20c34b',
          'D2': 'cdc51c1b23b156079c6a464c6ae2671d09854df350767f511853a57dc17e92ff'}
HLIF = re.compile(r'^(encoding\.emb_lif|data_block\.\d+\.\S+)\.neuron\.(b|tau)$')
NHLIF = dict(F=14, D=16)
MANIFEST = os.path.join(HERE, 'qa33_mitbih_config_manifest.json')
MANIFEST_SHA = REG.MIT_MANIFEST_SHA
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params')
DELTA = ('hippo_T', 'neo_key_mem', 'attn_causal', 'epoch')
PARAMS = {c: REG.MIT_PARAMS['Km' if c == 'Km' else 'Kms' if c == 'Kms' else PROP[c][0]] for c in PROP}
assert PARAMS['F4'] == 1083264 and PARAMS['D4'] == 904320
NLAYERS = {c: (8 if PROP[c][0] == 'D' else 9 if c == 'Km' else 10) for c in PROP}   # syops spiking layers (Km's key LIF never runs)
MAC_REG = dict(REG.MIT_MAC_M)
KLMOD = 'data_block.0.ssa.k_lif.neuron'
RUN_FILES = REG.MIT_RUN_FILES                                      # read once per run, hashed, listed (Codex BV P1-1)
REEVAL_SAME = ('model_state/config.pt', 'model_state/best+model.pt', 'log/final+result.csv', 'log/neuron_energy.csv')
NE_HEAD = ['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J']
NE_F = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron', 'data_block.0.ssa.attn_lif.neuron',
        'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron', 'data_block.0.mlp.fc2.lif.neuron',
        'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron']
NE_D = ['encoding.emb_lif.neuron', 'data_block.0.ssa.q_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron', 'data_block.0.ssa.attn_lif.neuron',
        'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron', 'data_block.0.mlp.fc2.lif.neuron']
FR_HEAD = ['shuffle_replay', 'loss', 'overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'total_op', 'ACop', 'MACop', 'capacity',
           'firing_rate', 'energy', 'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'neuron_lif_uJ',
           'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers',
           'kappa', 'n_test']
BL_HEAD = ['epoch', 'train_loss', 'train_ce', 'train_mse', 'val_loss', 'val_ce', 'val_mse', 'val_tot_acc', 'val_acc', 'val_f1', 'val_pre']
FLAGS = []


class Stop(SystemExit):
    pass


def stop(msg):
    print(f'STOP: {msg}')
    raise Stop(1)


def sp(c):
    return PROP[c][1]


# stored rows the judge reuses: label -> list of (suite, cond token, training sha, seeds)
STORED = {k: [(su, c, sha, seeds) for su, c, sha, seeds in v] for k, v in REG.MIT_STORED.items()}
assert set(STORED) == set(STOREDC) and all(c == sp(k) for k, v in STORED.items() for _, c, _, _ in v)
# sha256 of the stored rows (the RESULT tokens as written, seeds in the listed order): F4 = the qa16 / qa29 / qa31 registered hashes,
# D4 = the qa16 registered hashes (forecasting/summarize_qa16.py); recomputed at this registration and equal
STORED_HASH = {
    ('F4', 'flif-v1-mitbih-rd'): '16f6e8701c8229cd1b5523ba469641882148304428cb3fd30e58082de0187269',
    ('F4', 'flif-v1-mitbih-qa15t'): '338937e9c6eb89f165c8f1b72994aaf06237b486858ad2ffba2b3dc28ecb50db',
    ('D4', 'flif-v1-mitbih-r1'): 'b697b39a1bf5fb2f419a061c50008aec7307f0f4c49b6df5a643c8e11a3c53f8',
    ('D4', 'flif-v1-mitbih-qa15t'): 'e6bda3d3c0abd4cbff8350ec3db3f1069560fa565941640d16737ffe78d71bca',
}
GATES = {'gateF': ('F4', POP), 'gateD': ('D4', SPK)}                 # gate key -> (stored label, cond token); seed 42
BASEKEYS = ('exp cond dataset seed lr val overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 acc1 acc2 acc3 acc4 '
            'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_test syn_energy_uJ '
            'firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir').split()
NUMF = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'syn_energy_uJ', 'firing_rate', 'rho_hippo', 'n_test', 'params', 'time_s')
UNIT = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4', 'acc0', 'acc1', 'acc2',
        'acc3', 'acc4', 'rho_hippo')
POSF = ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syn_energy_uJ')
FIXED = dict(exp='nsmt_flif_v1_cls', dataset='MITBIH', lr='0.01', val='0', alpha='0.5', lr_final='0', n_test='32833', wdx='1', pe='0')
AUX = dict(F='0', D='0.1')
_RAW = {}


# ---------------------------------------------------------------- reading
def strict_raw(path):
    """every non-empty line a RESULT line of key=value tokens, non-empty parts, no repeated key; the token order kept"""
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


def keys_of(c):
    """the registered RESULT field order of condition c: ht right after wdx for T_h 1 / 2 (after asm, before lpad; neither present)"""
    th = PROP[c][2]
    i = BASEKEYS.index('wdx') + 1
    return BASEKEYS[:i] + (['ht'] if th != 4 else []) + BASEKEYS[i:]


def match(d, c, epochs='30'):
    """the row is condition c of the protocol: cond token, ht token (only for T_h 1 / 2), lr / val / pe / epochs, no option token"""
    th = PROP[c][2]
    want = dict(cond=sp(c), lr='0.01', dataset='MITBIH', wdx='1', val='0', pe='0', epochs=epochs, epochs_run=epochs)
    if any(d.get(k) != v for k, v in want.items()):
        return False
    if d.get('ht') != (str(th) if th != 4 else None):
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


def check_row(d, c, where, epochs='30'):
    fam = PROP[c][0]
    if list(d) != keys_of(c):
        stop(f'{where}: fields differ from the registered set / order of {c}: {sorted(set(d) ^ set(keys_of(c)))[:8] or "order"}')
    for k in NUMF:
        fnum(d, k, where)
    fixed = dict(FIXED, cond=sp(c), aux=AUX[fam], epochs=epochs, epochs_run=epochs)
    if PROP[c][2] != 4:
        fixed['ht'] = str(PROP[c][2])
    for k, v in fixed.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (want {v})')
    if d['seed'] not in S5:
        stop(f'{where}: unexpected seed {d["seed"]}')
    for k in UNIT:
        if not 0 <= fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    if fam == 'D':
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: D has no Neocortex)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')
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
    if d['params'] != str(PARAMS[c]):
        stop(f'{where}: params={d["params"]} (registered {PARAMS[c]})')
    for k in DEC:
        exact(d[k], k, where)
    arith(d, where)
    if not re.fullmatch(r'[0-9a-f]{7,40}', d['sha']):
        stop(f'{where}: sha={d["sha"]}')


F32 = Fr(1, 2 ** 22)                                               # float32 metric arithmetic (2 ulp at 1.0)


def dec(sv, where, k):
    """a plain printed decimal as (exact value, half a unit of its last digit)"""
    m = re.fullmatch(r'\d+\.(\d+)', sv)
    if not m:
        stop(f'{where}: {k}={sv} is not a plain decimal')
    return Fr(sv), Fr(1, 2 * 10 ** len(m.group(1)))


def arith(d, where):
    """Codex BV P1-2: the printed values of a row agree with each other within their printed rounding (exact Fractions):
    f1 = mean(f1_0..f1_4); average_acc = sensitivity = mean(acc0..acc4) (half a unit of each printed value + F32 for the float32
    metric arithmetic); total_fft_uJ - neuron_model_fft_uJ = total_direct_uJ - neuron_model_direct_uJ = syn_energy_uJ (the halves of
    the three printed values)"""
    v = {k: dec(d[k], where, k) for k in ('f1', 'average_acc', 'sensitivity', 'total_fft_uJ', 'neuron_model_fft_uJ', 'total_direct_uJ',
                                          'neuron_model_direct_uJ', 'syn_energy_uJ') + tuple(f'f1_{i}' for i in range(5))
         + tuple(f'acc{i}' for i in range(5))}
    for k, parts in (('f1', [f'f1_{i}' for i in range(5)]), ('average_acc', [f'acc{i}' for i in range(5)]),
                     ('sensitivity', [f'acc{i}' for i in range(5)])):
        mean = sum((v[x][0] for x in parts), Fr(0)) / 5
        bound = v[k][1] + sum((v[x][1] for x in parts), Fr(0)) / 5 + F32
        if abs(v[k][0] - mean) > bound:
            stop(f'{where}: {k}={d[k]} differs from the mean of {parts[0]}..{parts[-1]} ({float(mean):.7f}) beyond the printed rounding')
    for tot, neu in (('total_fft_uJ', 'neuron_model_fft_uJ'), ('total_direct_uJ', 'neuron_model_direct_uJ')):
        if abs(v[tot][0] - v[neu][0] - v['syn_energy_uJ'][0]) > v[tot][1] + v[neu][1] + v['syn_energy_uJ'][1]:
            stop(f'{where}: {tot} - {neu} = {float(v[tot][0] - v[neu][0]):.6f} != syn_energy_uJ={d["syn_energy_uJ"]} within the printed '
                 'rounding')


def tag_of(c, epochs=30):
    th = PROP[c][2]
    return f"{sp(c)}_lr0.01_v0_wdx" + (f'_ht{th}' if th != 4 else '') + (f'_e{epochs}' if epochs != 30 else '')


def base_name(c, s):
    """the exact run folder name config.py writes (_iso): T_h in xaT / ssaT; _nkm / _nkms after _ng1 (before _nresms)"""
    fam, _, th, km = PROP[c]
    if fam == 'D':
        return f'seed{s}_rec0_tau2.0_wmfull_ssaT{th}_nope_nalif_wdx'
    nk = {'graded': '_nkm', 'lif': '_nkms'}.get(km, '')
    return f'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT{th}_nope_xaquery_ng1{nk}_nresms_nalif_psi0.5_nromemd_wdx'


def run_dir_re(c, s, epochs=30):
    a = '0.1' if PROP[c][0] == 'D' else '0.0'
    return (r'\d{6}\+' + re.escape(f'{tag_of(c, epochs)}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384'
                                   f'+num_heads+8+alpha+{a}+mlp_ratios+1.0+epoch+{epochs}+lr+0.01+gating+attn'))


def folder_exact(d, c, suite, s, epochs=30):
    """.../<suite>/MITBIH/<date>/<date>+<tag>+seed<s>+...+epoch+<E>+lr+0.01+gating+attn/<base_name>, nothing else"""
    p = d.get('dir', '')
    q = p.split('/')
    return (p == os.path.normpath(p) and p.startswith('/') and len(q) >= 6 and q[-1] == base_name(c, s)
            and re.fullmatch(run_dir_re(c, s, epochs), q[-2]) is not None and re.fullmatch(r'\d{6}', q[-3]) is not None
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


def load_part(cls, key, suite, cond, sha, seeds):
    out = {}
    for d in strict_raw(os.path.join(cls, suite, 'raw.txt')):
        if not match(d, key):
            continue
        s = d.get('seed')
        where = f'{suite} {cond} seed {s} (stored {key})'
        if s not in seeds:
            stop(f'{where}: unexpected seed (want {list(seeds)})')
        if s in out:
            stop(f'{where}: duplicate seed')
        check_row(d, key, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want {sha})')
        if not folder_exact(d, key, suite, s):
            stop(f'{where}: run folder is not the registered name ({base_name(key, s)}): {d.get("dir")}')
        out[s] = d
    if set(out) != set(seeds):
        stop(f'{suite} {cond} (stored {key}): seeds {sorted(out)} (want {list(seeds)})')
    hk = (key, suite)
    if hk not in STORED_HASH:
        stop(f'stored {key} {suite}: no content hash registered')
    if row_hash(out, seeds) != STORED_HASH[hk]:
        stop(f'{suite} {cond} (stored {key}): the rows differ from the content fixed at registration (hash {row_hash(out, seeds)[:12]})')
    return out


def load_stored(cls, key):
    out = {}
    for suite, cond, sha, seeds in STORED[key]:
        part = load_part(cls, key, suite, cond, sha, seeds)
        if set(part) & set(out):
            stop(f'stored {key}: a seed in two parts')
        out.update(part)
    if set(out) != set(S5):
        stop(f'stored {key}: seeds {sorted(out)} (want {list(S5)})')
    return out


def load_new(cls, sha):
    out = {k: {} for k in NEWC}
    seen = set()
    for d in strict_raw(os.path.join(cls, ST, 'raw.txt')):
        s = d.get('seed')
        where = f'{ST} {d.get("cond")} ht {d.get("ht")} seed {s}'
        m = [k for k in NEWC if match(d, k)]
        if len(m) != 1:
            stop(f'{where}: unexpected row ({len(m)} registered conditions match)')
        k = m[0]
        if s not in S5:
            stop(f'{where}: unexpected seed (registered {list(S5)})')
        if s in out[k]:
            stop(f'{where}: duplicate seed')
        check_row(d, k, where)
        if d.get('sha') != sha:
            stop(f'{where}: training sha {d.get("sha")} (want the registering commit {sha})')
        if not folder_exact(d, k, ST, s):
            stop(f'{where}: run folder is not the registered name (suite {ST}, tag {tag_of(k)}, {base_name(k, s)}): {d.get("dir")}')
        if os.path.realpath(d['dir']) in seen:
            stop(f'{where}: run folder used twice')
        seen.add(os.path.realpath(d['dir']))
        out[k][s] = d
    for k in NEWC:
        if set(out[k]) != set(S5):
            stop(f'{ST} {k}: seeds {sorted(out[k])} (want {list(S5)})')
    return out


# ---------------------------------------------------------------- config / artifacts
def same(g, v):
    """value and type (1.0 is not 1, True is not 1); lists element by element; a device by its string"""
    if isinstance(v, dict) and set(v) == {'__device__'}:
        return type(g).__name__ == 'device' and str(g) == v['__device__']
    if isinstance(v, list):
        return type(g) is list and len(g) == len(v) and all(same(a, b) for a, b in zip(g, v))
    if isinstance(v, dict):
        return type(g) is dict and set(g) == set(v) and all(same(g[k], v[k]) for k in v)
    return type(g) is type(v) and g == v


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


_MAN = {}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        if sha256(MANIFEST) != MANIFEST_SHA:
            stop(f'{MANIFEST}: sha256 {sha256(MANIFEST)} (want the reviewed {MANIFEST_SHA})')
        m = json.load(open(MANIFEST))
        if (set(m) != {'note', 'runspec', 'base', 'cond'} or set(m['base']) != {'F', 'D'} or set(m['runspec']) != set(RUNSPEC)
                or set(m['cond']) != set(NEWC) | set(GATES)
                or any(set(v) != {'family'} | set(DELTA) for v in m['cond'].values())
                or any(set(b) & (set(DELTA) | set(RUNSPEC) | {'seed'}) for b in m['base'].values())):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


# hand-written registered subset of config.pt (independent of the manifest; qa31 PROTO + the family keys)
PROTO = dict(lr=0.01, max_lr=0.005, batch_size=512, scheduler='cosine', warm_up_epoch=0, lr_warmup=-1.0, weight_decay=0.0001,
             wd_exclude_1d=1, cls_head_dropout=0.0, head_wd=None, seq_len=187, embed_dim=384, num_heads=8, num_layers=1,
             time_num_layers=2, token_shuffle=False, crop_tokens=0, attn_scale_mult=1.0, neo_kd_w=0.0, head_pool='mean',
             pos_emb=False, keep_ratio=0.15, model='myModel', mitbih_val=False, patch_size=32, token_step=0, token_pad=0, token_lpad=0,
             neo_shuffle=False, neo_trep=0, neuron_all='lif', ssa_pe=0, pop_taus='4,8,16,32', neo_memoryless=False,
             neo_query_u0=0, neo_late_fuse=0, neo_qpos=0, neo_mtq='none', aux_past='none', neo_qform='none', neo_key_neo=0, neo_mcal=0,
             neo_linrec=0)
PROTO_FAM = dict(F=dict(alpha=0.0, hippo_ssa=False, hippo_xattn=True, hippo_xattn_mode='query', neo_neuron='pop_lif', neo_readout='memd',
                        neo_res='ms', neo_grad=1.0, pop_soma_init=0.5),
                 D=dict(alpha=0.1, hippo_ssa=True, hippo_xattn=False, hippo_xattn_mode='replace', neo_neuron='sj_lif', neo_readout='spike',
                        neo_res='none', neo_grad=0.5, pop_soma_init=None))


def expect_cfg(key, s, epoch=None):
    m = manifest()
    e = dict(m['cond'][key])
    fam = e.pop('family')
    want = dict(m['base'][fam], **e, seed=int(s))
    c = GATES[key][0] if key in GATES else key
    _, _, th, km = PROP[c]
    hand = dict(PROTO, **PROTO_FAM[fam], hippo_T=th, neo_key_mem=km, attn_causal=0, epoch=30 if epoch is None else epoch, seed=int(s))
    if epoch is not None:
        want['epoch'] = epoch
    return want, hand, c


def cfg_problems(cfg, key, s, d, epoch=None):
    """config.pt of a run: exactly the manifest keys (base + cond entry + seed + runspec) with their values and types, the hand-written
    subset, and run-specific keys that agree with the row and its folder (epoch: the tests' override for the 1-epoch smoke runs)"""
    want, hand, c = expect_cfg(key, s, epoch)
    bad = {}
    keys = set(want) | set(RUNSPEC)
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    for k, v in list(want.items()) + list(hand.items()):
        if k not in cfg or not same(cfg[k], v):
            bad[k] = (cfg.get(k, '<absent>'), v)
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and f'/MITBIH/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
    mp = cfg.get('model_params')
    if not (type(mp) is int and mp == PARAMS[c] and str(mp) == d['params']):
        bad['model_params'] = (mp, PARAMS[c], d['params'])
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    return bad


FR_SAME = ('overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'f1_0', 'f1_1', 'f1_2',
           'f1_3', 'f1_4', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ',
           'rho_neo', 'rho_hippo', 'n_test')
BL_SAME = (('val_f1', 'f1'), ('val_tot_acc', 'overall_acc'), ('val_acc', 'average_acc'), ('val_pre', 'precision'))


def read_real(p, where):
    """the bytes of a real (not linked, no link on the way) non-empty file, read once: the bytes parsed are the bytes hashed"""
    if not (os.path.isfile(p) and not os.path.islink(p) and os.path.realpath(p) == os.path.abspath(p)):
        stop(f'{where}: no real {os.path.basename(p)}')
    with open(p, 'rb') as f:
        b = f.read()
    if not b:
        stop(f'{where}: {os.path.basename(p)} is empty')
    return b


def csv_rows(b, name, head, where):
    """comma-separated bytes with exactly the registered header: rows as dicts"""
    try:
        L = [ln.rstrip('\r') for ln in b.decode('utf-8').split('\n') if ln.strip()]
    except UnicodeDecodeError:
        stop(f'{where}: {name} is not utf-8 text')
    if not L:
        stop(f'{where}: {name} is empty')
    h = [x.strip() for x in L[0].split(',')]
    if h != head:
        stop(f'{where}: {name} header differs from the registered one ({sorted(set(h) ^ set(head))[:6] or "order"})')
    rows = [[x.strip() for x in ln.split(',')] for ln in L[1:]]
    if any(len(r) != len(h) for r in rows):
        stop(f'{where}: {name} has a row of another width')
    return [dict(zip(h, r)) for r in rows]


def data_check(path):
    """Codex BV P1-3: DATA = the manifest root_path of both families = qa33_reg.MIT_DATA, a real folder (no link on the way); the two
    CSV files real, with the registered sha256; no write bit on either file, the folder or its parent (the read-only snapshot)"""
    import stat
    m = manifest()
    roots = {m['base'][f].get('root_path') for f in ('F', 'D')}
    if path is None or roots != {path} or path != REG.MIT_DATA:
        stop(f'DATA {path} is not the manifest root_path {sorted(map(str, roots))} = the registered snapshot {REG.MIT_DATA}')
    if not os.path.isdir(path) or os.path.realpath(path) != os.path.normpath(path):
        stop(f'DATA {path}: not a real folder (a link on the way?)')
    out = {}
    for name, want in sorted(REG.MIT_CSV_SHA.items()):
        q = os.path.join(path, name)
        b = read_real(q, 'DATA')
        h = hashlib.sha256(b).hexdigest()
        if h != want:
            stop(f'DATA {q}: sha256 {h} (want the registered {want})')
        if os.stat(q).st_mode & 0o222:
            stop(f'DATA {q}: has a write bit (mode {stat.filemode(os.stat(q).st_mode)}; the snapshot is read-only)')
        out[name] = h
    for q in (path, os.path.dirname(path)):
        if os.stat(q).st_mode & 0o222:
            stop(f'DATA folder {q}: has a write bit (mode {stat.filemode(os.stat(q).st_mode)}; the snapshot is read-only)')
    return dict(path=path, csv_sha256=out, read_only=True)


def run_check(d, key, s, root, epoch=None):
    """one run folder (a new run: key = its condition; a gate run: gateF / gateD): a real folder below root; config.pt; best+model.pt
    (KEYSIG, fixed LIF buffers, finite); best_log_0.csv epochs 0..E-1 (its last row = the RESULT test values); final+result.csv = the
    row (its MACop recorded); neuron_energy.csv (header, modules, rho). Returns the report values and the hashes read"""
    import torch
    c = GATES[key][0] if key in GATES else key
    fam = PROP[c][0]
    E = 30 if epoch is None else epoch
    where = f'{key} seed {s}'
    if not under(d['dir'], root) or not under(os.path.join(d['dir'], 'model_state'), root):
        stop(f'{where}: run folder is not a real folder below {root}: {d["dir"]}')
    raw = {f_: read_real(os.path.join(d['dir'], f_), where) for f_ in RUN_FILES}
    cfg = torch.load(io.BytesIO(raw['model_state/config.pt']), map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, key, s, d, epoch)
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {dict(list(bad.items())[:6])}')
    bl = csv_rows(raw['log/best_log_0.csv'], 'best_log_0.csv', BL_HEAD, where)
    if [r['epoch'] for r in bl] != [str(i) for i in range(E)]:
        stop(f'{where}: best_log_0.csv epochs {[r["epoch"] for r in bl][:3]}..{[r["epoch"] for r in bl][-2:]} (want 0..{E - 1})')
    for r in bl:                                                   # Codex BV P1-2: every epoch-log value a finite number
        for k_ in BL_HEAD[1:]:
            fnum(r, k_, f'{where} best_log_0.csv epoch {r["epoch"]}')
    if any(bl[-1][a] != d[k] for a, k in BL_SAME):
        stop(f'{where}: best_log_0.csv last epoch != RESULT ' + str({a: (bl[-1][a], d[k]) for a, k in BL_SAME if bl[-1][a] != d[k]}))
    fr = csv_rows(raw['log/final+result.csv'], 'final+result.csv', FR_HEAD, where)
    if len(fr) != 1:
        stop(f'{where}: final+result.csv has {len(fr)} rows (want 1)')
    r = fr[0]
    want = {k: d[k] for k in FR_SAME}
    want.update(energy=f"{d['syn_energy_uJ']} uJ", firing_rate=f"{d['firing_rate']} %", capacity=f"{int(d['params']) / 1e6:.4f} M",
                shuffle_replay='False', n_spiking_layers=str(NLAYERS[c]))
    diff = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
    if diff:
        stop(f'{where}: final+result.csv != RESULT: {dict(list(diff.items())[:4])}')
    mm = re.fullmatch(r'(\d+\.\d{2}) M Ops', r['MACop'])
    ma = re.fullmatch(r'(\d+\.\d{2}) M Ops', r['ACop'])
    if not mm or not ma:
        stop(f'{where}: final+result.csv ACop {r["ACop"]!r} / MACop {r["MACop"]!r} is not "<x.xx> M Ops"')
    syn = Fr(9, 10) * Fr(ma.group(1)) + Fr(46, 10) * Fr(mm.group(1))   # uJ (0.9 pJ AC, 4.6 pJ MAC; ops in M)
    hb = Fr(9, 10) * Fr(1, 200) + Fr(46, 10) * Fr(1, 200) + HALF['syn_energy_uJ']
    if abs(syn - exact(d['syn_energy_uJ'], 'syn_energy_uJ', where)) > hb:
        stop(f'{where}: syn_energy_uJ={d["syn_energy_uJ"]} != 0.9 ACop + 4.6 MACop = {float(syn):.4f} uJ (final+result.csv) within the '
             'printed rounding')
    ne = csv_rows(raw['log/neuron_energy.csv'], 'neuron_energy.csv', NE_HEAD, where)
    mods = NE_D if fam == 'D' else [m for m in NE_F if m != KLMOD or c != 'Km']
    if [x['module'] for x in ne] != mods:
        stop(f'{where}: neuron_energy.csv modules {[x["module"] for x in ne]} (want {mods})')
    for x in ne:
        for kk in ('rho', 'rho_syops'):
            v = fnum(x, kk, f'{where} neuron_energy.csv')
            if not 0 <= v <= 1:
                stop(f'{where}: neuron_energy.csv {x["module"]} {kk}={x[kk]} outside [0, 1]')
    rk = next((float(x['rho']) for x in ne if x['module'] == KLMOD), None)
    check_weights(torch.load(io.BytesIO(raw['model_state/best+model.pt']), map_location='cpu'), c, where)
    return dict(mac=mm.group(1), ac=ma.group(1), k_fire_test=rk, rho={x['module']: float(x['rho']) for x in ne},
                files={f_: hashlib.sha256(b).hexdigest() for f_, b in raw.items()}, dir=d['dir'],
                result={k_: d[k_] for k_ in ('f1', 'overall_acc') + tuple(f'f1_{i}' for i in range(5)) + tuple(f'acc{i}' for i in range(5))})


def sd_sig(sd):
    return hashlib.sha256('\n'.join(f'{k}:{tuple(v.shape)}:{v.dtype}' for k, v in sorted(sd.items())).encode()).hexdigest()


def check_weights(sd, c, where):
    """best+model.pt is the registered model of the condition (KEYSIG), the hippocampus LIF buffers fixed (tau 2, b = 1 x T_h; F without
    a query LIF / q_linear, D with them), every floating tensor finite"""
    import torch
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: best+model.pt is not a state dict of tensors')
    if sd_sig(sd) != KEYSIG[c]:
        stop(f'{where}: best+model.pt keys / shapes / dtypes are not the registered {c} model ({len(sd)} tensors)')
    fam, th = PROP[c][0], PROP[c][2]
    hl = sorted(k for k in sd if HLIF.match(k))
    if len(hl) != NHLIF[fam] or any(sd[k].dtype != torch.float32 or sd[k].reshape(-1).tolist() != ([2.0] if k.endswith('.tau') else [1.0] * th)
                                    for k in hl):
        stop(f'{where}: best+model.pt hippocampus LIF buffers are not the fixed values (tau 2, b = 1 x T_h {th}; {len(hl)} tensors)')
    if (fam == 'F') == any('q_lif' in k or 'q_linear' in k for k in sd):
        stop(f'{where}: best+model.pt query LIF / q_linear tensors do not match the {fam} model')
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        stop(f'{where}: best+model.pt non-finite values in {bad[:4]}')


# ---------------------------------------------------------------- code
EXEC = ('.py', '.sh', '.bash', '.so', '.pyc', '.ipynb')


def outside_change(files):
    return [f for f in files if (('/results/' not in f and '/qa_2026' not in f) or f.endswith(EXEC))
            and f not in NONTRAIN and f not in TRAIN_CHANGED]


def blob_problems(blob_of):
    if set(TRAIN_BLOBS) != set(TRAIN_CHANGED):
        return [f'TRAIN_BLOBS keys != TRAIN_CHANGED: {sorted(set(TRAIN_BLOBS) ^ set(TRAIN_CHANGED))[:4]}']
    return [f for f in sorted(TRAIN_CHANGED) if blob_of(f) != TRAIN_BLOBS[f]]


def _top():
    return subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()


def code_same(sha):
    """the code at sha = BASE_SHA apart from TRAIN_CHANGED (with exactly the reviewed contents TRAIN_BLOBS) and NONTRAIN"""
    top = _top()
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


def registered_code(sha):
    """--sha = the commit of TAG = HEAD, tracked code clean, code_same"""
    top = _top()

    def rev(x):
        q = subprocess.run(['git', '-C', top, 'rev-parse', '-q', '--verify', x], capture_output=True, text=True)
        return q.stdout.strip() if q.returncode == 0 else None
    tc, sc, hc = rev(f'refs/tags/{TAG}^{{commit}}'), rev(f'{sha}^{{commit}}'), rev('HEAD')
    if tc is None or sc is None or hc is None or not (tc == sc == hc):
        stop(f'registered reading: --sha {sha} ({sc}), tag {TAG} ({tc}) and HEAD ({hc}) are not the same commit')
    q = subprocess.run(['git', '-C', top, 'status', '--porcelain', '--untracked-files=no', '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if q.returncode != 0 or q.stdout.strip():
        stop(f'registered reading: tracked code differs from HEAD or git status failed: {q.stdout.strip()[:200]}')
    return code_same(sha)


# ---------------------------------------------------------------- gates and weights
FREE = {'time_s', 'sha', 'dir'}


def gates(cls, sha):
    """the gate suite holds exactly the two gate rows (seed 42), each = its stored seed-42 row in every field but time_s / sha / dir"""
    rows = strict_raw(os.path.join(cls, GM, 'raw.txt'))
    if len(rows) != len(GATES):
        stop(f'{GM}: {len(rows)} rows (want {len(GATES)})')
    out = {}
    for key, (c, cond) in GATES.items():
        m = [d for d in rows if match(d, c)]
        if len(m) != 1 or m[0].get('seed') != '42':
            stop(f'{GM}: {len(m)} rows for {cond} (want 1, seed 42)')
        g, r = m[0], load_stored(cls, c)['42']
        where = f'gate {cond}'
        check_row(g, c, where)
        if g.get('sha') != sha:
            stop(f'{where}: sha {g.get("sha")} (want the registering commit {sha})')
        if not folder_exact(g, c, GM, '42'):
            stop(f'{where}: run folder is not the registered name (suite {GM}, {base_name(c, "42")}): {g.get("dir")}')
        if list(g) != list(r):
            stop(f'{where}: fields differ from the stored row: {sorted(set(g) ^ set(r)) or "order"}')
        diff = sorted(k for k in g if k not in FREE and g[k] != r[k])
        if diff:
            stop(f'{where}: differs from the stored row in {diff[:8]} ({ {k: (g[k], r[k]) for k in diff[:4]} })')
        out[key] = dict(cond=cond, stored_sha=r['sha'], fields=len(g) - len(FREE), f1=g['f1'], dir=g['dir'], row=g)
    return out


def reeval_path(suites_root):
    """results/<REEVAL> beside the log folder that holds the suites (classification/log -> classification/results)"""
    return os.path.join(os.path.dirname(os.path.realpath(suites_root)), 'results', REG.REEVAL)


def listed(dp, f, su):
    """the weight-list file set (= scripts/qa33_driver.sh): SHD suites *.pt / *.pth / run_hashes.sha256; MIT-BIH suites *.pt / *.pth /
    best_log_0.csv / final+result.csv / neuron_energy.csv"""
    if f.endswith(('.pt', '.pth')):
        return True
    if su in (REG.SHD_GATE, REG.SHD_MAIN):
        return f == 'run_hashes.sha256'
    return f in ('best_log_0.csv', 'final+result.csv', 'neuron_energy.csv')


def weight_list(path, suites_root):
    if not path or not os.path.isfile(path):
        stop(f'weight list {path}: missing')
    L = {}
    for i, ln in enumerate(open(path), 1):
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)\n?', ln)
        if not m:
            stop(f'weight list line {i}: not "<sha256>  <path>"')
        p = os.path.realpath(os.path.join(HERE, m.group(2)))
        if p in L:
            stop(f'weight list line {i}: {m.group(2)} listed twice')
        L[p] = m.group(1)
    if len(L) != REG.N_WEIGHTS:
        stop(f'weight list: {len(L)} files (want {REG.N_WEIGHTS})')
    found = {reeval_path(suites_root)}
    for su in SUITES:
        for dp, _, fs in os.walk(os.path.join(suites_root, su)):
            found |= {os.path.realpath(os.path.join(dp, f)) for f in fs if listed(dp, f, su)}
    if found != set(L):
        stop(f'weight list != the registered file set of the four suites + the re-evaluation json: only listed '
             f'{sorted(set(L) - found)[:2]}, only on disk {sorted(found - set(L))[:2]}')
    bad = [p for p, h in sorted(L.items()) if not os.path.isfile(p) or sha256(p) != h]
    if bad:
        stop(f'weight files changed since the list was written: {bad[:3]}')
    return L


def weights_check(path, runs, suites_root):
    """every MIT-BIH run this judge read (gates + main): its five files (RUN_FILES) are listed with the hashes the judge read, and the
    MIT-BIH part of the list is exactly these files; returns the summary and the list (path -> sha256)"""
    L = weight_list(path, suites_root)
    want = {}
    for k, v in runs.items():
        for f_, h in v['files'].items():
            want[os.path.realpath(os.path.join(v['dir'], f_))] = (k, f_, h)
    bad = [f'{k}: {f_}' for p, (k, f_, h) in want.items() if L.get(p) != h]
    if bad:
        stop(f'weight list: files the judge read are not listed with the hash it read: {bad[:3]}')
    mit = {p for p in L if any(p.startswith(os.path.realpath(os.path.join(suites_root, su)) + os.sep) for su in (GM, ST))}
    if mit != set(want):
        stop(f'weight list: MIT-BIH files {len(mit)} != the {len(want)} files of the judged runs')
    return dict(files=len(L), mit_files=len(mit), sha256=sha256(path)), L


def _close(a, b, tol):
    return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) and abs(a - b) <= tol


def reeval_check(path, runs, L, sha, suites_root):
    """Codex BV P1-1: the re-evaluation json (reeval_qa33_mitbih.py) ties the tested weights to the judged numbers. It must be the
    listed file (weight list sha256 = the bytes read here), a registered re-evaluation of sha on DATA = the snapshot, cover exactly the
    judged runs (same folders), carry for every run the sha256 of the config.pt / best+model.pt / final+result.csv / neuron_energy.csv
    bytes it evaluated / compared = the hashes this judge read, a macro-F1 and per-class F1 within F1_TOL of the RESULT row and a
    key-LIF rho within RHO_TOL of neuron_energy.csv (None where the module is absent: K_m). Returns a summary"""
    p = reeval_path(suites_root)
    if os.path.realpath(path) != p:
        stop(f'--reeval {path}: not results/{REG.REEVAL} beside the judged log folder')
    b = read_real(p, 're-evaluation json')
    h = hashlib.sha256(b).hexdigest()
    if L.get(p) != h:
        stop(f'{REG.REEVAL}: sha256 {h[:12]} is not the weight-list entry ({str(L.get(p))[:12]})')
    try:
        o = json.loads(b.decode('utf-8'))
    except ValueError:
        stop(f'{REG.REEVAL}: not json')
    want = dict(what='qa33 MIT-BIH re-evaluation', registered=True, sha=sha, tag=TAG, batch_size=REG.REEVAL_BATCH, f1_tol=REG.F1_TOL,
                rho_tol=REG.RHO_TOL, data=dict(path=REG.MIT_DATA, csv_sha256=dict(REG.MIT_CSV_SHA), read_only=True))
    bad = {k: o.get(k) for k, v in want.items() if o.get(k) != v}
    if bad:
        stop(f'{REG.REEVAL}: header fields differ from a registered re-evaluation of {sha}: {str(bad)[:300]}')
    R = o.get('runs')
    if not isinstance(R, dict) or set(R) != set(runs):
        stop(f'{REG.REEVAL}: runs {sorted(R or {})[:3]}... != the {len(runs)} judged runs')
    dev = dict(f1=0., f1_cls=0., rho=0.)
    for lab, r in sorted(runs.items()):
        e = R[lab]
        where = f'{REG.REEVAL} {lab}'
        if not isinstance(e, dict) or e.get('dir') != r['dir']:
            stop(f'{where}: folder {e.get("dir") if isinstance(e, dict) else e} (judged {r["dir"]})')
        fe = e.get('files') or {}
        diff = [f_ for f_ in REEVAL_SAME if fe.get(f_) != r['files'][f_]]
        if diff:
            stop(f'{where}: sha256 of {diff} differ from the files this judge read (the evaluated weights are not the judged ones)')
        if e.get('n') != 32833:
            stop(f'{where}: n {e.get("n")} (want 32833)')
        res = r['result']
        if not _close(e.get('f1'), float(res['f1']), REG.F1_TOL):
            stop(f'{where}: re-evaluated macro-F1 {e.get("f1")} != RESULT f1 {res["f1"]} (tolerance {REG.F1_TOL})')
        fc = e.get('f1_cls')
        if not (isinstance(fc, list) and len(fc) == 5 and all(_close(fc[i], float(res[f'f1_{i}']), REG.F1_TOL) for i in range(5))):
            stop(f'{where}: re-evaluated per-class F1 {fc} != RESULT f1_0..f1_4 (tolerance {REG.F1_TOL})')
        kr = e.get('k_lif_rho', 'absent')
        if r['k_fire_test'] is None:
            if kr is not None:
                stop(f'{where}: key-LIF rho {kr} but neuron_energy.csv has no {KLMOD}')
        elif not _close(kr, r['k_fire_test'], REG.RHO_TOL):
            stop(f'{where}: re-evaluated key-LIF rho {kr} != neuron_energy.csv {r["k_fire_test"]} (tolerance {REG.RHO_TOL})')
        dev['f1'] = max(dev['f1'], abs(e['f1'] - float(res['f1'])))
        dev['f1_cls'] = max(dev['f1_cls'], max(abs(fc[i] - float(res[f'f1_{i}'])) for i in range(5)))
        if r['k_fire_test'] is not None:
            dev['rho'] = max(dev['rho'], abs(kr - r['k_fire_test']))
        r['k_fire_reeval'] = kr
    return dict(sha256=h, runs=len(R), max_dev=dev)


# ---------------------------------------------------------------- statistics
def exact(sv, key, where):
    """a printed value as an exact rational: f1 with exactly 6 decimals, syn_energy_uJ with exactly 2"""
    if not re.fullmatch(r'\d+\.\d{%d}' % DEC[key], sv):
        stop(f'{where}: {key}={sv} is not a plain decimal with {DEC[key]} decimals')
    return Fr(sv)


HALF = {k: Fr(1, 2 * 10 ** n) for k, n in DEC.items()}
T05, T01, T15 = Fr(1, 2), Fr(1, 10), Fr(3, 2)


def rule(d):
    m = sum(d, Fr(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= T05 and pos >= NEED) else 'worse' if (m <= -T05 and neg >= NEED) else 'no clear difference'
    return m, pos, neg, v


def _cmp(d, ea, eb):
    m, pos, neg, v = rule(d)
    ex = (sum(ea, Fr(0)) / len(ea)) / (sum(eb, Fr(0)) / len(eb))
    return dict(m=m, ex=ex, pos=pos, neg=neg, verdict=v, bar='pass' if (m >= T01 and ex <= T15) else 'below',
                bar_rev='pass' if (-m >= T01 and 1 / ex <= T15) else 'below')


def vals(M, c, key, where):
    return [exact(M[c][s][key], key, f'{where} {c} seed {s}') for s in S5]


def cmp_pair(M, a, b, where):
    """a - b on f1 (%p): the seed rule, bar A and bar B, the exact 4-corner rounding check, and the energy ratio corners (cost labels).
    The nominal verdict and bars are kept under 'nominal'; verdict / status / bar / bar_rev / reading are the effective ones"""
    fa, fb = vals(M, a, 'f1', where), vals(M, b, 'f1', where)
    ea, eb = vals(M, a, 'syn_energy_uJ', where), vals(M, b, 'syn_energy_uJ', where)
    d = [100 * (x - y) for x, y in zip(fa, fb)]
    bd = 100 * 2 * HALF['f1']
    he = HALF['syn_energy_uJ']
    r = _cmp(d, ea, eb)
    alt = [_cmp([x + sf * bd for x in d], [x + se * he for x in ea], [x - se * he for x in eb])
           for sf, se in itertools.product((1, -1), (1, -1))]
    bad = [l_ for l_ in ('verdict', 'bar', 'bar_rev') if any(a_[l_] != r[l_] for a_ in alt)]
    up = [_cmp(d, [x + se * he for x in ea], [x - se * he for x in eb])['ex'] for se in (1, -1)]
    out = dict(kind='pair', name=f'{a} - {b}', d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(r['m']),
               mean_exact=str(r['m']), pos=r['pos'], neg=r['neg'], energy_x=float(r['ex']), energy_exact=str(r['ex']),
               energy_x_corners=[float(x) for x in up], _ex=r['ex'], _up=up, bound=float(bd),
               rounding='stable' if not bad else 'rounding boundary: ' + ', '.join(bad) + ' differ at a corner (withheld)',
               nominal=dict(verdict=r['verdict'], bar=r['bar'], bar_rev=r['bar_rev']))
    if bad:
        FLAGS.append(f'{where}: {", ".join(bad)}')
    out.update(effective(out))
    return out


def cmp_inter(M, p1, p2, where):
    """(a1 - b1) - (a2 - b2) seed by seed on f1 (%p): the 5-seed verdict only, with the 2-corner rounding check (all d moved by the
    bound of four printed values)"""
    (a1, b1), (a2, b2) = p1, p2
    f = {c: vals(M, c, 'f1', where) for c in (a1, b1, a2, b2)}
    d = [100 * ((f[a1][i] - f[b1][i]) - (f[a2][i] - f[b2][i])) for i in range(len(S5))]
    bd = 100 * 4 * HALF['f1']
    m, pos, neg, v = rule(d)
    alt = [rule([x + sf * bd for x in d])[3] for sf in (1, -1)]
    stable = all(x == v for x in alt)
    if not stable:
        FLAGS.append(f'{where}: verdict differs at a corner')
    out = dict(kind='inter', name=f'({a1} - {b1}) - ({a2} - {b2})', d=[float(x) for x in d], d_exact=[str(x) for x in d],
               mean_d=float(m), mean_exact=str(m), pos=pos, neg=neg, bound=float(bd),
               rounding='stable' if stable else 'rounding boundary: verdict differs at a corner (withheld)', nominal=dict(verdict=v))
    out.update(effective(out))
    return out


def observed(n, kind):
    """the reading of a nominal result: shown / reversed / (pair) bar only / reverse bar only / not shown"""
    if n['verdict'] == 'better':
        return 'shown'
    if n['verdict'] == 'worse':
        return 'reversed'
    if kind == 'inter':
        return 'not shown'
    return 'bar only' if n['bar'] == 'pass' else 'reverse bar only' if n['bar_rev'] == 'pass' else 'not shown'


def effective(c):
    """Codex BV P1-7: the one effective result of a comparison, used by the table, decision.json, every label text and the joint
    prediction scoring: a comparison at a rounding boundary is 'withheld' in its verdict, both bars and its reading; otherwise the
    nominal verdict / bars and their reading"""
    w = c['rounding'] != 'stable'
    n = c['nominal']
    e = dict(verdict='withheld' if w else n['verdict'], reading='withheld' if w else observed(n, c['kind']))
    if c['kind'] == 'pair':
        e.update(bar='withheld' if w else n['bar'], bar_rev='withheld' if w else n['bar_rev'])
    e['status'] = e['verdict']
    return e


def reading(c):
    return effective(c)['reading']


def gaptext(c, gid):
    e = effective(c)
    t = (f"{gid} {c['name']} {c['mean_d']:+.4f} %p ({c['pos']} seeds positive, {c['neg']} negative of 5), verdict {e['verdict']}, "
         f"reading {e['reading']}")
    if c['kind'] == 'pair':
        t += f", energy A / B x{c['energy_x']:.4f}, bar A {e['bar']}, bar B {e['bar_rev']}"
    return t


SETTING = 'MIT-BIH, 11 tokens, relative position bias off'


def _lab(c, shown, reversed_, none):
    v = reading(c)
    if v == 'withheld':
        return 'withheld (rounding boundary): no registered label is drawn'
    return shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else '')


def rep_label(C):
    a1 = C['A1']
    t = _lab(a1, f'{SETTING}: repetition helps F at the 5-seed rule (F at T_h 4 clearly above T_h 1)',
             f'{SETTING}: F at T_h 1 is clearly above F at T_h 4 (reversed: fewer hippocampus repetitions clearly better)',
             f'{SETTING}: no clear difference between F at T_h 4 and T_h 1 (not an equivalence)')
    beside = '; '.join(gaptext(C[g], g) for g in ('A1', 'A2', 'A3', 'A4', 'A9', 'A10') if g in C)
    return dict(result=reading(a1), text=f"{t} [{beside}; A9 / A10 are readings only (no label)]")


def _cost(c, gid, cheap_is_b, ok_mac, names, mac_note):
    """the qa32 cost-label rule on comparison c: the cheaper candidate is B (cheap_is_b, roles swapped: A1 / A2) or A (H1). names =
    (cheap, expensive, accuracy-loss wording). Order when several fail (Codex BV P1-8): rounding -> accuracy -> MAC count -> cost"""
    cheap, dear, loss_txt = names
    rv = 'better' if cheap_is_b else 'worse'                         # the verdict that means 'the expensive one clearly more accurate'
    rat = ([1 / c['_ex']] + [1 / r for r in c['_up']]) if cheap_is_b else ([c['_ex']] + list(c['_up']))   # E(cheap) / E(dear)
    tail = (f" [{gaptext(c, gid)}; syops synaptic energy E({cheap}) / E({dear}) x{float(rat[0]):.4f} (corners {float(rat[1]):.4f} / "
            f"{float(rat[2]):.4f}); attention products are not in syops]")
    if c['rounding'] != 'stable':
        return dict(result='withheld (rounding boundary)', accuracy_part=None, cost_part=None,
                    text=f'{SETTING}: withheld (rounding boundary): {gid} differs at a rounding corner; no cost label' + tail)
    v = effective(c)['verdict']
    acc = 'no clear accuracy loss' if v != rv else loss_txt
    cost = (f'{cheap} cheaper' if all(r < 1 for r in rat) else f'{cheap} not cheaper' if all(r >= 1 for r in rat)
            else 'within the energy rounding')
    if not ok_mac:
        cost = 'MAC count differs from the registered one'
        FLAGS.append(f'{gid} cost label: {mac_note} (cost part withheld)')
    elif cost == 'within the energy rounding':
        FLAGS.append(f'{gid} cost label: E({cheap}) / E({dear}) {float(rat[0]):.6f} within the energy rounding')
    if v != rv and cost == f'{cheap} cheaper':
        res, text = 'supported', (f'{SETTING}: {cheap} is cheaper than {dear} in estimated synaptic energy without a clear accuracy loss '
                                  '(not an equivalence, non-inferiority or significance claim; one comparison on one task, a single fixed '
                                  'test set; the observed mean, the seed signs and both bars stand beside)')
    elif v == rv:
        res, text = 'not supported (accuracy)', f'{SETTING}: not supported (accuracy): {loss_txt}; cost part: {cost}'
    elif not ok_mac:
        res, text = 'withheld (MAC count)', (f'{SETTING}: withheld (MAC count): {mac_note}; the cause is looked at before any cost '
                                             f'reading; accuracy part: {acc}')
    elif cost == f'{cheap} not cheaper':
        res, text = 'not supported (cost)', f'{SETTING}: not supported (cost): {cheap} is not cheaper than {dear}; accuracy part: {acc}'
    else:
        res, text = 'withheld (cost)', (f'{SETTING}: withheld (cost): E({cheap}) / E({dear}) crosses 1 within the energy rounding; '
                                        f'accuracy part: {acc}')
    return dict(result=res, accuracy_part=acc, cost_part=cost, text=text + tail)


def th_cost_label(c, gid, th, ok_mac):
    return _cost(c, gid, True, ok_mac, (f'F at T_h {th}', 'F at T_h 4', f'F at T_h 4 is clearly more accurate than at T_h {th}'),
                 f'an F{th} run or the F4 reproduction-gate run (seed 42) has a MAC count other than the registered '
                 f'{MAC_REG[f"F{th}"]} / {MAC_REG["F4"]} M')


def k_cost_label(h1, ok_mac):
    return _cost(h1, 'H1', False, ok_mac, ('F (keys from the hippocampus spikes)', 'K_m (graded keys from the Neocortex membrane)',
                                           'K_m is clearly more accurate than F'),
                 f'a K_m or K_ms run has a MAC count other than the registered {MAC_REG["Km"]} / {MAC_REG["Kms"]} M')


def split_label(C):
    a7 = C['A7']
    r = reading(a7)
    res = {'shown': 'supported', 'reversed': 'against', 'withheld': 'withheld'}.get(r, 'not shown')
    t = {'supported': f"{SETTING}: supported: F's macro-F1 gap over D is clearly larger at T_h 1 than at T_h 4 (A7 interaction) -- F kept a larger advantage over D with fewer hippocampus repetitions; not evidence that repetitions are needed by F (A1 only compares F at T_h 4 and 1 under this protocol) and not a functional split of the two pathways",
         'against': f"{SETTING}: against: F's macro-F1 gap over D is clearly smaller at T_h 1 than at T_h 4 (A7 interaction) -- not evidence about the need for repetitions (A1 only compares F at T_h 4 and 1 under this protocol)",
         'withheld': f'{SETTING}: withheld (rounding boundary): no registered label is drawn',
         'not shown': f"{SETTING}: not shown: no clear change of F's gap over D between T_h 1 and T_h 4 (A7; not an equivalence)"}[res]
    return dict(result=res, text=f"{t} [{gaptext(a7, 'A7')}; beside: {gaptext(C['A5'], 'A5')}; {gaptext(C['A8'], 'A8')}]")


def _good(v):
    return isinstance(v, float) and math.isfinite(v) and v >= REG.KEY_LIF_MIN


def k_activity(ext):
    """K_ms key activity (a low-activity warning): the key-LIF test firing of the tested weights >= KEY_LIF_MIN in every seed, in both
    sources when the re-evaluation was checked (neuron_energy.csv rho and the re-evaluation json rho; Codex BV P1-1) -> 'pass'; else
    'low activity' (not a proof of silence); it limits the H2 / H3 labels only"""
    per = {s: ext[('Kms', s)]['k_fire_test'] for s in S5}
    per_re = {s: ext[('Kms', s)].get('k_fire_reeval', 'not checked') for s in S5}
    both = all(v != 'not checked' for v in per_re.values())
    ok = all(_good(per[s]) for s in S5) and (not both or all(_good(per_re[s]) for s in S5))
    return dict(result='pass' if ok else 'low activity', per_seed=per, per_seed_reeval=per_re if both else None,
                sources='neuron_energy.csv + re-evaluation' if both else 'neuron_energy.csv only (re-evaluation not checked)',
                threshold=REG.KEY_LIF_MIN)


def key_label(h2, act):
    fire = ' / '.join('n/a' if not isinstance(act['per_seed'][s], float) else f"{100 * act['per_seed'][s]:.4g}" for s in S5)
    tail = (f"; same parameter count and initial values, trained separately (a key current produced the same way, not a numerically "
            f"identical current); K_ms key-LIF test firing {fire} % ({act['sources']}; activity {act['result']}) [{gaptext(h2, 'H2')}]")
    if act['result'] != 'pass':
        return dict(result='withheld (low activity)', text=(f'H2 label withheld: low K_ms key activity (test firing < '
                                                             f'{100 * REG.KEY_LIF_MIN:.1f} % in a seed; a low-activity warning, not a proof '
                                                             'of silence); the H2 numbers stand' + tail))
    return dict(result=reading(h2), text=_lab(
        h2, f'{SETTING}: the graded membrane key (K_m) is clearly better than passing a key current produced the same way through the '
            'key LIF (K_ms; separately trained models)',
        f'{SETTING}: passing a key current produced the same way through the key LIF (K_ms) is clearly better than the graded key '
        '(K_m; separately trained models)',
        f'{SETTING}: no clear difference between the graded membrane key (K_m) and a key current produced the same way through the key '
        'LIF (K_ms; separately trained models; not an equivalence)') + tail)


def ref_label(h3, act):
    tail = f" [{gaptext(h3, 'H3')}; per seed H3 = H1 + H2, not an independent result]"
    if act['result'] != 'pass':
        return dict(result='withheld (low activity)', text='H3 label withheld: low K_ms key activity (see the H2 label); the H3 numbers stand' + tail)
    return dict(result=reading(h3), text=_lab(
        h3, f'{SETTING}: F (spike keys from the hippocampus) is clearly better than K_ms (spike keys from the Neocortex membrane current)',
        f'{SETTING}: K_ms (spike keys from the Neocortex membrane current) is clearly better than F (spike keys from the hippocampus)',
        f'{SETTING}: no clear difference between F and K_ms (spike keys from two input paths; not an equivalence)') + tail)


def comparisons(M):
    C = {}
    for gid, kind, x, y in list(REG.MIT_CMP) + list(REG.CMP_AUX):
        C[gid] = cmp_pair(M, x, y, gid) if kind == 'pair' else cmp_inter(M, x, y, gid)
    return C


def seed_conc(c):
    """(d_123 + d_1024) / sum_s d_s of a comparison (report only; seeds qa33_reg.CONC_SEEDS fixed before the results; NA when the sum is
    0; can exceed 100 % or be negative when signs cancel)"""
    d = dict(zip(S5, (Fr(x) for x in c['d_exact'])))
    tot = sum(d.values(), Fr(0))
    part = sum((d[s] for s in REG.CONC_SEEDS), Fr(0))
    if tot == 0:
        return dict(value=None, text='NA (sum of d = 0)', part=float(part), total=0.0)
    v = part / tot
    return dict(value=float(v), exact=str(v), text=f'{100 * float(v):.1f} %', part=float(part), total=float(tot))


def mac_ok(ext, c):
    return bool(ext) and all(ext[(c, s)]['mac'] == MAC_REG[c] for s in S5)


def mac_scope(ext, runs):
    """Codex BV P1-8: the MAC scope of each cost label (see the docstring)"""
    gate = (runs.get('gateF seed 42') or {}).get('mac') == MAC_REG['F4']
    return dict(th1=mac_ok(ext, 'F1') and gate, th2=mac_ok(ext, 'F2') and gate, cost=mac_ok(ext, 'Km') and mac_ok(ext, 'Kms'))


def labels_of(C, ext, act, runs):
    ms = mac_scope(ext, runs)
    return dict(rep_label=rep_label(C), th1_cost_label=th_cost_label(C['A1'], 'A1', 1, ms['th1']),
                th2_cost_label=th_cost_label(C['A2'], 'A2', 2, ms['th2']), split_label=split_label(C),
                cost_label=k_cost_label(C['H1'], ms['cost']), key_label=key_label(C['H2'], act),
                reference_label=ref_label(C['H3'], act))


LABEL_KEYS = ('rep_label', 'th1_cost_label', 'th2_cost_label', 'split_label', 'cost_label', 'key_label', 'reference_label')
TWIN = {'F1': 'F4', 'F2': 'F4', 'Km': 'F4', 'Kms': 'F4', 'D1': 'D4', 'D2': 'D4'}


# ---------------------------------------------------------------- build
def build(cls, sha, check_code=True, check_art=True, weights=None, log=None, data=None, reeval=None):
    """the MIT-BIH reading; registered = code checked (registered_code) + artifacts + weight list + DATA snapshot + re-evaluation json;
    labels only then"""
    del FLAGS[:]
    log = log or os.path.join(HERE, 'log')
    if check_art and not weights:
        stop('a full reading needs --weights (the weight list written right after stage 2)')
    if check_code and check_art and (data is None or reeval is None):
        stop('a registered reading needs --data (the read-only snapshot) and --reeval (results/' + REG.REEVAL + ')')
    code = registered_code(sha) if check_code else False
    dat = data_check(data) if data is not None else None
    g = gates(cls, sha)
    Sx = {k: load_stored(cls, k) for k in STOREDC}
    Nw = load_new(cls, sha)
    M = dict(Sx, **Nw)
    ext, runs, wl, rv = {}, {}, None, None
    if check_art:
        for key, x in g.items():
            runs[f'{key} seed 42'] = run_check(x['row'], key, '42', os.path.join(log, GM))
        for c in NEWC:
            for s in S5:
                ext[(c, s)] = run_check(Nw[c][s], c, s, os.path.join(log, ST))
                runs[f'{c} seed {s}'] = ext[(c, s)]
        wl, L = weights_check(weights, runs, log)
        if reeval is not None:
            rv = reeval_check(reeval, runs, L, sha, log)
    if data is not None:
        dat = data_check(data)                                     # again after the reading (the snapshot unchanged throughout)
    C = comparisons(M)
    nf = len(FLAGS)
    rep = {}
    he = HALF['syn_energy_uJ']
    for c, t in TWIN.items():
        ea, eb = vals(M, c, 'syn_energy_uJ', 'R'), vals(M, t, 'syn_energy_uJ', 'R')
        ex = sum(ea, Fr(0)) / sum(eb, Fr(0))
        up = [sum((x + sg * he for x in ea), Fr(0)) / sum((x - sg * he for x in eb), Fr(0)) for sg in (1, -1)]
        rep[f'{c} / {t}'] = dict(energy_x=float(ex), energy_exact=str(ex), corners=[float(x) for x in up])
    del FLAGS[nf:]
    registered = bool(code is True and check_art and wl is not None and rv is not None and dat is not None)
    act = (k_activity(ext) if ext else dict(result='not checked (no artifacts)', per_seed={s: None for s in S5}, per_seed_reeval=None,
                                             sources='none', threshold=REG.KEY_LIF_MIN))
    if registered:
        labels = labels_of(C, ext, act, runs)
    else:
        labels = {k: dict(result='none (not a registered reading)', text='not a registered reading: no label') for k in LABEL_KEYS}
    Cj = {k: {kk: v for kk, v in c.items() if not kk.startswith('_')} for k, c in C.items()}
    o = dict(sha=sha, task='MIT-BIH', registered_reading=registered,
             registration=dict(registered=registered, code_checked=code is True, artifacts_checked=bool(check_art),
                               weights=wl, gate_rows=len(g), rows=sum(len(v) for v in Nw.values()), artifacts=len(runs), tag=TAG,
                               manifest_sha256=MANIFEST_SHA, data=dat, reeval=rv,
                               official='only with the driver line "ALL DONE" (judge rc 0 and the weight list re-checked after it)'),
             gates={k: {kk: v for kk, v in x.items() if kk != 'row'} for k, x in g.items()},
             comparisons=Cj, readings={k: c['reading'] for k, c in C.items()}, verdicts={k: c['status'] for k, c in C.items()},
             labels=labels, kms_activity=act,
             report_only=dict(energy_to_twin=rep, mac=({f'{c} seed {s}': ext[(c, s)]['mac'] for c in NEWC for s in S5} if ext else None),
                              mac_gates=({k: v['mac'] for k, v in runs.items() if k.startswith('gate')} if runs else None),
                              mac_registered=MAC_REG, mac_scope=mac_scope(ext, runs) if ext else None,
                              k_fire_test={c: [ext[(c, s)]['k_fire_test'] for s in S5] for c in ('Kms', 'F1', 'F2')} if ext else None,
                              k_fire_reeval=({c: [ext[(c, s)].get('k_fire_reeval') for s in S5] for c in ('Kms', 'F1', 'F2')}
                                             if rv else None),
                              seed_concentration={g_: seed_conc(C[g_]) for g_ in ('H2', 'H3')}),
             seeds=list(S5))
    o['cells'] = {k: dict(f1_per_seed=[float(rows[s]['f1']) for s in S5], f1=st.mean(float(rows[s]['f1']) for s in S5),
                          syn_energy_uJ_per_seed=[float(rows[s]['syn_energy_uJ']) for s in S5],
                          syn_energy_uJ=st.mean(float(rows[s]['syn_energy_uJ']) for s in S5),
                          rho_hippo_per_seed=[float(rows[s]['rho_hippo']) for s in S5],
                          rho_neo=None if PROP[k][0] == 'D' else st.mean(float(rows[s]['rho_neo']) for s in S5),
                          params=int(rows['42']['params']), sha=sorted({rows[s]['sha'] for s in S5}))
                  for k, rows in M.items()}
    o['rounding_flags'] = list(FLAGS)
    mf = dict(sha=sha, weights=wl, data=dat, reeval=rv, runs=runs) if runs else None
    return o, mf


# ---------------------------------------------------------------- output
def crow(gid, c):
    e = effective(c)
    ds = ' / '.join(f'{x:+.4f}' for x in c['d'])
    if c['kind'] == 'inter':
        return f"| {gid} {c['name']} | {ds} | {c['mean_d']:+.4f} | {c['pos']} / {c['neg']} | {e['verdict']} | (inter) | | | {e['reading']} |"
    return (f"| {gid} {c['name']} | {ds} | {c['mean_d']:+.4f} | {c['pos']} / {c['neg']} | {e['verdict']} | {c['energy_x']:.4f}x | "
            f"{e['bar']} | {e['bar_rev']} | {e['reading']} |")


def markdown(o):
    C = o['comparisons']
    reg = o['registered_reading']
    r = o['registration']
    L = [f"# qa33 MIT-BIH judge (parts A T_h 1 / 2 and K keys from the membrane; sha {o['sha']})", '',
         ('**NOT a registered reading**: no label' if not reg else
          f"registered reading: {TAG}; code = {BASE_SHA} + the registered change; {r['gate_rows']} gates = their stored "
          f"rows; {r['rows']} new rows; {r['artifacts']} run folders checked; weight list {r['weights']['files']} files "
          f"({r['weights']['mit_files']} MIT-BIH) re-hashed; DATA = the read-only snapshot {r['data']['path']}; re-evaluation json "
          f"{r['reeval']['runs']} runs (max |dF1| {r['reeval']['max_dev']['f1']:.2e}, max |d rho| {r['reeval']['max_dev']['rho']:.2e})"), '',
         'd = 100 (f1_A - f1_B) %p, f1 = last-epoch test macro-F1; energy = mean syn_energy_uJ A / B; seeds 42 / 7 / 2026 / 123 / 1024; '
         'rule |mean| >= 0.5 %p and >= 4 of 5 seeds; bar A mean >= +0.1 %p at <= 1.5x, bar B the reverse; exact rounding corners; a '
         'withheld comparison is withheld in its verdict, bars and reading (one effective result). A9 / A10: readings only.', '',
         '| comparison A - B | per seed (%p) | mean | + / - | verdict | energy A / B | bar A | bar B | reading |',
         '|---|---|---|---|---|---|---|---|---|'] + [crow(k, c) for k, c in C.items()]
    L += ['', '## registered labels' if reg else '## labels (none: not a registered reading)', '']
    L += [f"- {k}: **{v['result']}** — {v['text']}" for k, v in o['labels'].items()]
    L += ['', f"K_ms key activity (>= {REG.KEY_LIF_MIN}; {o['kms_activity']['sources']}): {o['kms_activity']['result']}", '',
          '## report only (no verdict)', '', '| condition / twin | mean syn energy ratio | corners |', '|---|---|---|']
    L += [f"| {k} | {v['energy_x']:.4f} | {v['corners'][0]:.4f} / {v['corners'][1]:.4f} |" for k, v in o['report_only']['energy_to_twin'].items()]
    L += ['', 'Seed concentration (d_123 + d_1024) / sum d (report only; NA if the sum is 0; can exceed 100 %): '
          + ', '.join(f"{k} {v['text']}" for k, v in o['report_only']['seed_concentration'].items())]
    L += ['', '| cond | macro-F1 % per seed | mean | syn uJ | rho_hippo per seed | params | sha |', '|---|---|---|---|---|---|---|']
    for k, v in o['cells'].items():
        L.append(f"| {k} | {' / '.join(f'{100 * x:.2f}' for x in v['f1_per_seed'])} | {100 * v['f1']:.3f} | {v['syn_energy_uJ']:.3f} | "
                 f"{' / '.join(f'{x:.4f}' for x in v['rho_hippo_per_seed'])} | {v['params']} | {' '.join(v['sha'])} |")
    if o['report_only']['mac']:
        L += ['', 'MAC counts (final+result.csv MACop; registered ' + ', '.join(f'{k} {v}' for k, v in MAC_REG.items()) + '): '
              + ', '.join(f'{k} {v}' for k, v in {**o['report_only']['mac_gates'], **o['report_only']['mac']}.items())
              + f"; label MAC scope {o['report_only']['mac_scope']}"]
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in o['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default=os.path.join(HERE, 'results'))
    ap.add_argument('--log', default=os.path.join(HERE, 'log'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', OUTN))
    ap.add_argument('--sha', required=True, help='the registering commit as the short sha the runs record')
    ap.add_argument('--weights', default=None)
    ap.add_argument('--data', default=None, help='the DATA folder of the runs = the manifest root_path = the read-only snapshot')
    ap.add_argument('--reeval', default=None, help=f'the re-evaluation json (results/{REG.REEVAL})')
    ap.add_argument('--precheck', action='store_true', help='before any training: stored rows, manifest, code, DATA')
    ap.add_argument('--gate-only', action='store_true', help='after stage 1: precheck + the reproduction gates and their run folders')
    ap.add_argument('--no-artifacts', action='store_true', help='skip run folders and the weight list (tests; no label)')
    ap.add_argument('--no-code-check', action='store_true', help=f'skip the git comparison with {BASE_SHA} (tests; no label)')
    a = ap.parse_args(argv)
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if a.precheck or a.gate_only:
        for k in STOREDC:
            load_stored(a.cls, k)
        m = manifest()
        if not a.no_code_check:
            registered_code(a.sha)
        dat = data_check(a.data) if a.data is not None else None
        if a.precheck:
            print(f'PRECHECK PASS: {len(STOREDC)} stored conditions load (registered seeds, sha and content hashes), config manifest base '
                  f'F {len(m["base"]["F"])} / D {len(m["base"]["D"])} keys, {len(m["cond"])} cond entries (sha256 {MANIFEST_SHA[:12]}), '
                  + ('the code check was skipped (--no-code-check)' if a.no_code_check
                     else f'code at {a.sha} = tag = HEAD = {BASE_SHA} + the registered change')
                  + ('' if dat is None else f'; DATA = the manifest root_path = the read-only snapshot {dat["path"]} (both CSV sha256 '
                                            'registered, no write bits)'))
            return
        g = gates(a.cls, a.sha)
        W = {} if a.no_artifacts else {k: run_check(x['row'], k, '42', os.path.join(a.log, GM)) for k, x in g.items()}
        print(f'GATE PASS: {len(g)} rows = their stored rows (' + ', '.join(f"{x['cond']} f1 {x['f1']}" for x in g.values())
              + f'), sha {a.sha}; ' + ('run folders not checked (--no-artifacts)' if a.no_artifacts else
                                       f'{len(W)} run folders: config.pt (manifest gate entries), weights, best_log_0.csv 0..29, '
                                       'final+result.csv = row, neuron_energy.csv'))
        return
    if os.path.exists(os.path.join(a.out, 'decision.json')):
        stop(f'{a.out} already holds a decision.json (an earlier reading is not overwritten)')
    reg_out = os.path.realpath(os.path.join(HERE, 'results', OUTN))
    ro = os.path.realpath(a.out)
    if (a.no_artifacts or a.no_code_check) and (ro == reg_out or ro.startswith(reg_out + os.sep)):
        stop(f'{a.out}: the registered output folder takes a registered reading only')
    o, mf = build(a.cls, a.sha, check_code=not a.no_code_check, check_art=not a.no_artifacts, weights=a.weights, log=a.log,
                  data=a.data, reeval=a.reeval)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(o)
    json.dump(o, open(os.path.join(a.out, 'decision.json'), 'w'), indent=1, allow_nan=False)
    if mf:
        json.dump(mf, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1, allow_nan=False)
    open(os.path.join(a.out, 'summary.md'), 'w').write(md)
    print(md)
    return o


if __name__ == '__main__':
    main()
