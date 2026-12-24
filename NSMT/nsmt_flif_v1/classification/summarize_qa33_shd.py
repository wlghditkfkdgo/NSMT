"""MODI 2026-12-24 (qa33 / E35; pre-registered in docs/MODI_PROJECT_LOG.md). SHD judge of the qa33 pool (scripts/qa33_driver.sh,
run_shd_qa30.sh, train_shd_qa30.py; user decision 12-24 ~10:4x: the six pending items pasted back as the reply). Parts A (hippocampus
repetitions T_h 1 / 2), B (relative position bias on) and C (causal attention mask, Codex BP C-ii). Registration constants:
qa33_reg.py. The row, artifact, gate and weight checks follow summarize_qa32_shd.py (same trainer, same RESULT fields + the new
tokens); the MIT-BIH judge is summarize_qa33_mitbih.py, the joint table summarize_qa33.py.

Protocol: SHD 10 ms x 1 s -> 100 tokens of 700 counts; training = official train without speaker 9 (7,329), validation = speaker 9
(827), checkpoint = best validation accuracy (earlier epoch on ties), the official test (2,264) once. Key = test accuracy as exact
counts k / 2,264 (%p). Seeds 42 / 7 / 2026 / 123 / 1024; 50 epochs.
  F4 / D4  stored qa30 rows (72a795f44): F = pop LIF (na) memd query, D = Spikformer(DE); T_h 4, bias off, no mask
  F1 F2 D1 D2   --hippo_T 1 / 2 (HT=1|2; RESULT token hippo_T=<T>)                                       part A, new
  Fb Db    --ssa_pe 1 (PE=1, the relative position bias on; RESULT pe=1)                                     part B, new
  Fc Dc    --attn_causal 1 (CAUSAL=1: every attention block keeps key tokens j <= query token i, the attn_window = -1 band
           multiplied into the scores; RESULT token causal=1)                                                 part C, new
Registered comparisons (qa33_reg.SHD_CMP; d_s = 100 (k_A,s - k_B,s) / 2,264 %p, exact Fractions):
  pair  A1 F4 - F1, A2 F4 - F2, A3 D4 - D1, A4 D4 - D2, A5 F1 - D1, A6 F2 - D2, B1 Fb - Db, B2 F4 - Db, B3 Db - D4, B4 Fb - F4,
        C1 F4 - Dc, C2 Dc - D4, C3 Fc - F4, C4 Fc - Dc
  pair  A9 F2 - F1, A10 D2 - D1 (qa33_reg.CMP_AUX; Codex BV P2: the direct comparison of the two shortened settings; reading only,
        no label; a T_h 2 advantage is read from A9 only, never from the A1 and A2 verdicts)
  inter A7 (F1 - D1) - (F4 - D4), A8 (F2 - D2) - (F4 - D4), B5 (Fb - Db) - (F4 - D4), C5 (Fc - F4) - (Dc - D4): per seed the
        difference of the two gaps; the 5-seed verdict only (no bar, no energy, no reading beyond shown / reversed / not shown)
accuracy_verdict: better = mean >= +0.5 and >= 4 of 5 seeds positive; worse = mean <= -0.5 and >= 4 of 5 negative; else no clear
difference (exact counts: never on a rounding boundary). Bars (pair only; separate adoption indicators): bar A = mean >= +0.1 and
mean syn energy A / B <= 1.5; bar B (reverse) = mean <= -0.1 and B / A <= 1.5; a bar that flips with the energies moved by half their
last printed digit (the two corners, exact Fractions) is 'withheld'. Reading (pair): shown (better), reversed (worse); for no clear
difference: bar only, reverse bar only, bar withheld, not shown.
Energy-boundary bars (Codex BV P1-7, P3): unlike the MIT-BIH judge (printed 6-decimal F1: a comparison at a rounding corner is withheld
as a whole), the SHD accuracy is an exact count, so the accuracy verdict is never withheld here; only a bar whose pass / below flips at
an energy corner is 'withheld' (reading 'bar withheld'), and the accuracy verdict and every label drawn from it stand.
Registered labels (only in a registered reading: --sha = the tag commit = HEAD, tracked code clean, code = BASE_SHA + the registered
change; full artifacts, gate re-checked, weight list):
  rep_label (A1 = F4 - F1): shown -> "repetition helps F at the 5-seed rule"; reversed -> T_h 1 clearly above T_h 4 for F; otherwise
     no clear difference (the bar reading named); A2 / A3 / A4 readings beside.
  th1_cost_label / th2_cost_label (A1 / A2; the qa32 cost-label rule (accuracy part, energy ratio at the ratio and both corners) with
     roles swapped: the cheaper candidate is F1 / F2): supported = "F at T_h 1 (2) cheaper than at T_h 4 without a clear accuracy
     loss" iff the A1 (A2) verdict is not 'better' (T_h 4 not clearly higher) AND E(F1) / E(F4) (E(F2) / E(F4)) < 1 at the ratio and
     at both rounding corners AND the MAC scope holds: all 10 rows of F1 (F2) and F4 (5 new rows + the 5 stored qa30 F rows; RESULT
     MAC_op_M = qa33_reg.SHD_MAC_M); otherwise 'not supported (accuracy)' (verdict better), 'withheld (MAC count)', 'not supported
     (cost)' (>= 1 at all three) or 'withheld (cost)' (crosses 1 within the rounding); order when several fail (Codex BV P1-8):
     accuracy -> MAC count -> cost (no rounding withholding of the verdict in SHD). The text always carries the mean, the seed signs,
     the reading and both bars (A: T_h 4 >= +0.1 %p at <= 1.5x; B: T_h 1 / 2 >= +0.1 %p at <= 1.5x). Never an equivalence or
     non-inferiority claim.
  split_label (A7): shown (F's gap over D larger at T_h 1 than at T_h 4) -> 'supported'; reversed -> 'against'; else 'not shown'; the
     A5 (F1 - D1) and A8 readings beside.
     (Codex BU P2-6: 'supported' = F kept a larger advantage over D with fewer repetitions; never read as repetitions being
     needed by F or as a functional split of the pathways; A1 only compares F at T_h 4 and 1 under this protocol.)
  bias_label (B1 = Fb - Db) and causal_label (C1 = F4 - Dc) (Codex BV P1-6): result in {shown, reversed, not shown, withheld} from
     the accuracy verdict alone (better / worse / no clear difference; 'withheld' is not reachable with exact counts); the full
     reading (bar only, reverse bar only, bar withheld, not shown) and both bars are separate fields (reading, bar, bar_rev) and are
     named in the text. Beside: B2 (F4 - Db), B3 (Db - D4), B4 (Fb - F4), B5 (interaction) / C2 (Dc - D4), C3 (Fc - F4), C4 (Fc -
     Dc), C5 (interaction). A change of F's gap over D is claimed only from the registered interaction: B5 = B1 - (F4 - D4) and C5 =
     C4 - (F4 - D4) ('reversed' = the gap is clearly smaller, 'shown' = clearly larger); a 'not shown' pair is never read as a gap
     decrease; which side moved is read from B3 / B4 (C2 / C3) separately. For C1 (F unmasked vs D masked) C1 - (F4 - D4) = -C2.
Report only (no verdict): energy ratio of every new condition to its T_h 4 / default twin (F1 F2 Fb Fc / F4, D1 D2 Db Dc / D4);
hippocampus firing rho_hippo; MAC counts; per-seed tables in seed order 42 / 7 / 2026 / 123 / 1024; attention products (attn_ops.csv:
estimates of the non-zero products; note: under the causal mask the q k^T count is of the full N x N product, the mask is applied
after it, so it is not reduced by the mask; with the bias, A v counts every non-zero biased score).
Fail-closed (Stop, exit 2): every RESULT row (new and stored) passes the row checks (registered field set and order, fixed values,
ranges, exact count ratios, syn = 0.9 AC + 4.6 MAC, parameter and spiking-layer counts); the stored file = its registered sha256 and
sha; the new rows exactly the 8 conditions x 5 seeds with the registered sha, and the tokens hippo_T=<1|2> / causal=1 only where
registered (right after pe=); (registered reading) the gate re-checked (--gate_raw + its run folders), the artifacts of every new run
(exact folder names, config.pt = the manifest qa33_shd_config_manifest.json (sha256 registered) + a hand-written subset + run-specific
keys, checkpoint.pth and best+model.pt = the registered state-dict signature KEYSIG of the condition with the fixed hippocampus LIF
buffers (tau 2, b = 1 x T_h), finite values, the exact CSV headers, test_probs.npz reproducing the counts, the run's own hash record
log/run_hashes.sha256), and the weight list (--weights): 329 files = every .pt / .pth and run_hashes.sha256 of the two SHD suites,
every .pt / .pth, best_log_0.csv, final+result.csv and neuron_energy.csv of the two MIT-BIH suites and
results/flif-v1-qa33-mitbih-reeval.json (Codex BV P1-1), each with its listed sha256; the 42 SHD runs' 168 files = exactly the files
this judge read, with the hashes it read. The npz (--npz; Codex BV P1-3): its real path = the read-only snapshot
qa33_reg.SHD_NPZ_REAL (classification/dataset links there in the run worktree), the registered sha256, no write bit on the file, its
folder or the folder above.
Gate (--gate): the new rows are exactly F and D (pe 0, seed 42, 1 epoch) and equal the committed qa30 smoke rows in the 35 fields other
than time_s / sha / dir; with --gate_log_root also both gate run folders. --precheck: stored rows, gate reference, npz, manifest, code.
usage (classification folder):
  python summarize_qa33_shd.py --raw R --sha S --out O --npz N --log_root L --gate_raw G --ref REF --weights W
  python summarize_qa33_shd.py --gate --raw G --ref results/flif-v1-shd-qa30-smoke/raw.txt --sha S [--gate_log_root log/flif-v1-shd-qa33-gate]
  python summarize_qa33_shd.py --precheck --sha S [--no-code-check]
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa33_reg as REG  # noqa: E402

SEEDS = REG.SEEDS
NEWC = tuple(REG.SHD_NEW)                                            # F1 F2 D1 D2 Fb Db Fc Dc
STOREDC = ('F4', 'D4')
OLDC = ('F', 'M', 'S', 'P', 'L', 'D')                                 # the stored qa30 file (all rows parsed; F / D used)
# label -> family, T_h, pe, causal
PROP = {'F4': ('F', 4, '0', 0), 'D4': ('D', 4, '0', 0)}
for _c, (_f, _pe, _ht, _cz) in REG.SHD_NEW.items():
    PROP[_c] = (_f, int(_ht) if _ht else 4, _pe, 1 if _cz else 0)
NEED = REG.NEED
KEYS0 = ('exp dataset cond pe seed epochs epochs_run acc macro_f1 n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
         'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
         'acc_unseen45 macro_f1_unseen45 n_unseen45 acc_seen_train n_seen_train acc_val_spk n_val_spk best_epoch val_acc_best params '
         'params_used time_s sha dir').split()
FIXED = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', epochs='50', epochs_run='50', n='2264', n_unseen45='1840', n_seen_train='381',
             n_val_spk='43')
NVAL = 827
SUBN = dict(unseen45=1840, seen_train=381, val_spk=43)
# parameter counts (created, used without the weak decoder): T_h and the mask add none; the bias adds the relative tables (smoke rows)
PARAMS = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
          'D': (192256, 192256)}
for _c in STOREDC + NEWC:
    _k = ('Fb' if _c == 'Fb' else 'Db' if _c == 'Db' else PROP[_c][0])
    PARAMS[_c] = (REG.SHD_PARAMS[_k], REG.SHD_PARAMS_USED[_k])
assert PARAMS['F4'] == PARAMS['F'] and PARAMS['D4'] == PARAMS['D'] and PARAMS['Fb'] == (391736, 302136) and PARAMS['Db'] == (193848, 193848)
NLAYERS = dict(F=10, M=10, S=10, P=10, L=10, D=8)                    # spiking layers counted by syops (smoke rows: F family 10, D 8)
E_AC, E_MAC = 0.9, 4.6
ENERGY = ('syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ')
UNIT = ('acc', 'macro_f1', 'syops_firing_rate', 'rho_hippo', 'acc_unseen45', 'macro_f1_unseen45', 'acc_seen_train', 'acc_val_spk',
        'val_acc_best')
OUTWARD = 1 + 1e-6
NPZ = os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz')
NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
STORED_RAW = os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'raw.txt')
STORED_RAW_SHA = '2da96542e1ea190d3c27f38b8656d64387b30fa74c56faaef4e6a4bc1f722cb2'   # = qa30 manifest.json raw_sha256 (qa32's value)
STORED_SHA = '72a795f44'
REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
REF_SHA = 'a938342727f3936527856a556b13d1f4191603b3220189b27ea351151cbc00bb'          # the committed qa30 smoke rows
REF_KEYS = {('F', '0', '42'), ('D', '0', '42'), ('M', '0', '42'), ('P', '0', '42'), ('S', '0', '42'), ('L', '0', '42'), ('F', '1', '42')}
GATE_KEYS = {('F', '0', '42'): 'gateF', ('D', '0', '42'): 'gateD'}
GATE_SKIP = ('time_s', 'sha', 'dir')
MAC_REG = dict(REG.SHD_MAC_M)
# sha256 of the sorted "key:shape:dtype" lines of the state dict (checkpoint.pth and best+model.pt; the 1-epoch smoke runs at the
# registering code, log/scratch-qa33-smoke): T_h changes the length of the hippocampus LIF buffers b, the bias adds the relative
# tables, the mask adds nothing (Fc = F4, Dc = D4; config.pt and the folder name tell them apart). F4 = qa32's F signature.
KEYSIG = {'F4': '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b',
          'F1': '98c2cb91696d93a4a42c9c4acf0516765ebaf7bde1eff6dde0d028aaade74b4c',
          'F2': 'c33d4036a300f59dddf992c254de505887120120d29384371896d930ed05ee69',
          'Fb': '3756ca40a0f7ff1587a9366552de07ce5620b9aca8bd649fbb2d7bf18a33bb02',
          'Fc': '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b',
          'D4': '41fb242d9bed3024bfe2327e24f90c4d679e77340747176635c624393c449ddd',
          'D1': 'be336d74562e39705ccd1edb31a8db1d0ecff8937b4115e4d7e4810907e30298',
          'D2': 'c28e173ae6ec07c4a701d8a34e6e65247b79af3334f6031c9a815eaa76292839',
          'Db': 'c9bdafbcea2e54fca6630dda4541d33eb0adb734dcc7e995c468632c636d3dea',
          'Dc': '41fb242d9bed3024bfe2327e24f90c4d679e77340747176635c624393c449ddd'}
# the hippocampus-path LIF buffers (encoding.emb_lif and every data_block LIF): fixed tau [2.0] and b = [1.0] x T_h (smoke runs and the
# stored 50-epoch qa30 F / D seed 42 checkpoints); F has 7 such LIFs (no query LIF), D 8 (+ q_lif)
HLIF = re.compile(r'^(encoding\.emb_lif|data_block\.\d+\.\S+)\.neuron\.(b|tau)$')
NHLIF = dict(F=14, D=16)
FLAGS = []
MANIFEST = os.path.join(HERE, 'qa33_shd_config_manifest.json')
MANIFEST_SHA = REG.SHD_MANIFEST_SHA
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
           'best_val_acc')
DELTA = ('cond', 'hippo_T', 'ssa_pe', 'attn_causal', 'epoch')
# hand-written registered subset of config.pt (independent of the manifest)
CFG_COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0,
                  alpha=0.0, tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4,
                  wd_exclude_1d=1, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False, model='myModel', num_classes=20,
                  num_channels=700, seq_len=100, time_num_layers=2, neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0,
                  neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform='none', neo_key_mem='none')
CFG_FAM = dict(F=dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
                      neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False),
               D=dict(neo_neuron='sj_lif', pop_soma_init=None, hippo_xattn=False, hippo_xattn_mode='replace', neo_grad=0.5, neo_res='none',
                      neo_readout='spike', neo_linrec=0, hippo_ssa=True))
KLMOD = 'data_block.0.ssa.k_lif.neuron'
DIAG_HEAD = dict(
    F=['epoch', 'fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron',
       'fr:time_block.Mem.1.lif.neuron', 'fr:' + KLMOD, 'fr:data_block.0.ssa.v_lif.neuron', 'fr:data_block.0.ssa.attn_lif.neuron',
       'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron', 'fr:data_block.0.mlp.fc2.lif.neuron',
       'silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron', 'silent:time_block.Mem.1.lif.neuron', 'q_norm',
       'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc'],
    D=['epoch', 'fr:encoding.emb_lif.neuron', 'fr:' + KLMOD, 'fr:data_block.0.ssa.v_lif.neuron', 'fr:data_block.0.ssa.q_lif.neuron',
       'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
       'fr:data_block.0.mlp.fc2.lif.neuron', 'q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc'])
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
NE_HEAD = ['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J']
NE_MODS = dict(
    F=['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron', 'data_block.0.ssa.attn_lif.neuron',
       'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron', 'data_block.0.mlp.fc2.lif.neuron',
       'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron'],
    D=['encoding.emb_lif.neuron', 'data_block.0.ssa.q_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron', 'data_block.0.ssa.attn_lif.neuron',
       'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron', 'data_block.0.mlp.fc2.lif.neuron'])
NC = 100 * 128                                                        # N x C key / value entries per sample and step
RUN_HASH_FILES = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
                  'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv',
                  'log/attn_ops.csv', 'log/neuron_energy.csv')
WEIGHT_FILES = ('model_state/config.pt', 'model_state/checkpoint.pth', 'model_state/best+model.pt', 'log/run_hashes.sha256')
SETTING = 'SHD, 100 tokens'
TWIN = {'F1': 'F4', 'F2': 'F4', 'Fb': 'F4', 'Fc': 'F4', 'D1': 'D4', 'D2': 'D4', 'Db': 'D4', 'Dc': 'D4'}
# ------------------------------------------------------------------------------------------------- code at the registering commit
BASE_SHA, TAG = REG.BASE_SHA, REG.TAG
GS, MS = REG.SHD_GATE, REG.SHD_MAIN
SUITES = (REG.SHD_GATE, REG.SHD_MAIN, REG.MIT_GATE, REG.MIT_MAIN)
REG_OUT = os.path.join(HERE, 'results', REG.OUT_SHD)
TRAIN_CHANGED, NONTRAIN, TRAIN_BLOBS = REG.TRAIN_CHANGED, REG.NONTRAIN, REG.TRAIN_BLOBS
EXEC = ('.py', '.sh', '.bash', '.so', '.pyc', '.ipynb')


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def outside_change(files):
    """changed paths (below NSMT/nsmt_flif_v1, NSMT/scripts) that are neither text results, analysis records, nor registered files; an
    executable file below results/ or qa_2026* is outside the registered change too"""
    return [f for f in files if (('/results/' not in f and '/qa_2026' not in f) or f.endswith(EXEC))
            and f not in NONTRAIN and f not in TRAIN_CHANGED]


def blob_problems(blob_of):
    """TRAIN_CHANGED files whose content (git blob id, from blob_of(path)) is not the reviewed one in TRAIN_BLOBS"""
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
    """a registered reading runs at the registration: --sha = the commit of TAG = HEAD of this checkout, the tracked code below
    NSMT/nsmt_flif_v1 and NSMT/scripts unchanged from HEAD, and that code = BASE_SHA + the registered change (code_same)"""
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


# ---------------------------------------------------------------------------------------------------------------- rows
def fnum(d, k, where):
    try:
        v = float(d[k])
    except (ValueError, KeyError, TypeError):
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
    """half of the last printed digit of sv, exact"""
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return Fraction(1, 2) * Fraction(10) ** (int(m.group(3) or 0) - len(m.group(2) or ''))


def keys_of(c):
    """the registered RESULT field order of condition c: the new tokens right after pe= (hippo_T for T_h 1 / 2, causal for the mask)"""
    if c not in PROP:
        return list(KEYS0)
    _, th, _, cz = PROP[c]
    i = KEYS0.index('pe') + 1
    return KEYS0[:i] + (['hippo_T'] if th != 4 else []) + (['causal'] if cz else []) + KEYS0[i:]


def tokens(ln, where):
    t = ln.split()
    if not t or t[0] != 'RESULT':
        stop(f'{where}: not a RESULT line ({(t[0] if t else "")[:20]})')
    kv = [x.split('=', 1) for x in t[1:]]
    if any(len(x) != 2 or not x[0] or not x[1] for x in kv):
        stop(f'{where}: a token that is not key=value')
    if len({k for k, _ in kv}) != len(kv):
        stop(f'{where}: a key given twice')
    return dict(kv)


def label_of(d, where):
    """the registered condition of a new row: (cond, pe, hippo_T token, causal token) -> qa33_reg.SHD_NEW key"""
    key = (d.get('cond'), d.get('pe'), d.get('hippo_T'), d.get('causal'))
    m = [c for c, v in REG.SHD_NEW.items() if v == key]
    if len(m) != 1:
        stop(f'{where}: (cond, pe, hippo_T, causal) = {key} is not a registered qa33 condition')
    return m[0]


def check_row(d, where, c, epochs='50'):
    """c = the label (F4 / D4 / a new key) or a stored qa30 condition (F M S P L D); the field set and order of c, fixed values, ranges"""
    if list(d) != keys_of(c):
        stop(f'{where}: fields differ from the registered set / order of {c}: {sorted(set(d) ^ set(keys_of(c)))[:8] or "order"}')
    fam, th, pe, cz = PROP.get(c, (c, 4, '0', 0))
    fixed = dict(FIXED, pe=pe, epochs=epochs, epochs_run=epochs, cond=fam)
    if th != 4:
        fixed['hippo_T'] = str(th)
    if cz:
        fixed['causal'] = '1'
    for k, v in fixed.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (want {v})')
    if d['seed'] not in SEEDS:
        stop(f'{where}: unexpected seed {d["seed"]}')
    for k in KEYS0:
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
    if fam == 'D':
        if d['rho_neo'] != 'None':
            stop(f'{where}: rho_neo={d["rho_neo"]} (want None: D has no Neocortex)')
    elif not 0 <= fnum(d, 'rho_neo', where) <= 1:
        stop(f'{where}: rho_neo={d["rho_neo"]} outside [0, 1]')
    for k in ('params', 'params_used', 'time_s', 'best_epoch', 'n_spiking_layers', 'epochs', 'epochs_run'):
        if not re.fullmatch(r'0|[1-9]\d*', d[k]):
            stop(f'{where}: {k}={d[k]} is not a whole number')
    if int(d['n_spiking_layers']) != NLAYERS[fam]:
        stop(f'{where}: n_spiking_layers={d["n_spiking_layers"]} (want {NLAYERS[fam]})')
    if not 0 <= int(d['best_epoch']) < int(d['epochs']):
        stop(f'{where}: best_epoch={d["best_epoch"]} outside 0..{int(d["epochs"]) - 1}')
    want = PARAMS.get(c)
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


def parse_new(path, sha):
    """the new rows: exactly NEWC x SEEDS, every row a registered condition with its tokens, the registered sha"""
    rows = {}
    for where, ln in lines_of(path, os.path.basename(path)):
        d = tokens(ln, where)
        c = label_of(d, where)
        check_row(d, where, c)
        if d['sha'] != sha:
            stop(f'{where}: sha={d["sha"]} (want {sha})')
        key = (c, d['seed'])
        if key in rows:
            stop(f'{where}: duplicate {key}')
        rows[key] = d
    miss = [(c, s) for c in NEWC for s in SEEDS if (c, s) not in rows]
    if miss:
        stop(f'{os.path.basename(path)}: missing rows {miss[:6]}')
    return rows


def load_stored(path):
    """the committed qa30 rows (file sha256 registered): every row passes the qa30 checks; F / D pe 0 -> F4 / D4"""
    h = sha256(path)
    if h != STORED_RAW_SHA:
        stop(f'stored rows {path}: sha256 {h} (want {STORED_RAW_SHA})')
    rows = {}
    for where, ln in lines_of(path, 'stored qa30'):
        d = tokens(ln, where)
        c = d.get('cond')
        if c not in OLDC or d.get('pe') != '0':
            stop(f'{where}: condition {c} pe {d.get("pe")} not in the stored file ({OLDC}, pe 0)')
        check_row(d, where, {'F': 'F4', 'D': 'D4'}.get(c, c))
        if d['sha'] != STORED_SHA:
            stop(f'{where}: sha={d["sha"]} (want {STORED_SHA})')
        key = (c, d['seed'])
        if key in rows:
            stop(f'{where}: duplicate {key}')
        rows[key] = d
    miss = [(c, s) for c in OLDC for s in SEEDS if (c, s) not in rows]
    if miss:
        stop(f'stored qa30: missing {miss[:6]}')
    return {('F4', s): rows[('F', s)] for s in SEEDS} | {('D4', s): rows[('D', s)] for s in SEEDS}


# ---------------------------------------------------------------------------------------------------------------- gate
def gate(raw, ref, sha, glr=None, npz=NPZ):
    """the gate rows = the committed smoke rows F_pe0 / D_pe0 (35 fields); glr (the gate suite's log root; the driver and a registered
    reading give it): also both gate run folders (names, config, files, weights, test predictions, their own hash records)"""
    h = sha256(ref)
    if h != REF_SHA:
        stop(f'gate reference {ref}: sha256 {h} (want {REF_SHA})')
    R = {}
    for where, ln in lines_of(ref, 'ref'):
        d = tokens(ln, where)
        k = (d.get('cond'), d.get('pe'), d.get('seed'))
        if k in R:
            stop(f'{where}: duplicate {k}')
        R[k] = d
    if set(R) != REF_KEYS:
        stop(f'gate reference keys {sorted(R)}')
    G = {}
    for where, ln in lines_of(raw, 'gate'):
        d = tokens(ln, where)
        k = (d.get('cond'), d.get('pe'), d.get('seed'))
        if k not in GATE_KEYS:
            stop(f'{where}: gate row {k} (want exactly {sorted(GATE_KEYS)})')
        check_row(d, where, {'gateF': 'F4', 'gateD': 'D4'}[GATE_KEYS[k]], epochs='1')
        if d['sha'] != sha:
            stop(f'{where}: sha={d["sha"]} (want the registered {sha})')
        if k in G:
            stop(f'{where}: duplicate {k}')
        G[k] = d
    if set(G) != set(GATE_KEYS):
        stop(f'gate rows {sorted(G)} (want exactly {sorted(GATE_KEYS)})')
    fields = [f for f in KEYS0 if f not in GATE_SKIP]
    bad = {k: [f for f in fields if G[k][f] != R[k][f]] for k in sorted(G)}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        stop('gate mismatch: ' + '; '.join(f'{k}: ' + ', '.join(f'{f} {G[k][f]} vs {R[k][f]}' for f in v[:6]) for k, v in bad.items()))
    art = None
    if glr:
        root = os.path.realpath(glr)
        if os.path.basename(root) != GS:
            stop(f'gate: --gate_log_root {glr} is not the gate suite {GS}')
        yte, sub = load_test(npz)
        art = {}
        for k, d in sorted(G.items()):
            _, art[GATE_KEYS[k]] = run_check(d, GATE_KEYS[k], '42', root, yte, sub)
    print(f'gate PASS: {len(G)} rows {sorted(G)}, {len(fields)} fields each equal to the committed smoke rows (reference sha256 '
          f'{REF_SHA[:12]}, run sha {sha})' + ('; both gate run folders, configs, files, predictions and weights checked' if art
                                               else '; gate run folders not checked (no --gate_log_root)'))
    return dict(rows=len(G), fields=len(fields), dirs={GATE_KEYS[k]: d['dir'] for k, d in G.items()}, artifacts=art)


# ------------------------------------------------------------------------------------------------------------- artifacts
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(p, head, where):
    """a real (not linked) csv file whose header is exactly `head` with no repeated column; rows as dicts"""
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
    """the state dict is the registered model of condition c (key / shape / dtype signature), the hippocampus LIF buffers fixed (tau 2,
    b = 1 x T_h; F without a query LIF / q_linear, D with them), every floating tensor finite"""
    import torch
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: {what} is not a state dict of tensors')
    if sd_sig(sd) != KEYSIG[c]:
        stop(f'{where}: {what} keys / shapes / dtypes are not the registered {c} model ({len(sd)} tensors)')
    fam, th = PROP[c][0], PROP[c][1]
    hl = sorted(k for k in sd if HLIF.match(k))
    if len(hl) != NHLIF[fam] or any(sd[k].dtype != torch.float32 or sd[k].reshape(-1).tolist() != ([2.0] if k.endswith('.tau') else [1.0] * th)
                                    for k in hl):
        stop(f'{where}: {what} hippocampus LIF buffers are not the fixed values (tau 2, b = 1 x T_h {th}; {len(hl)} tensors)')
    if (fam == 'F') == any('q_lif' in k or 'q_linear' in k for k in sd):
        stop(f'{where}: {what} query LIF / q_linear tensors do not match the {fam} model')
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        stop(f'{where}: {what} non-finite values in {bad[:4]}')


def finite_cols(r, where, name, skip=()):
    for k, v in r.items():
        if k in skip:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            stop(f'{where}: {name} {k}={v} is not a number')
        if not math.isfinite(fv):
            stop(f'{where}: {name} {k}={v} is not finite')


def macro_f1(y, p, k=20):
    c = [[0] * k for _ in range(k)]
    for a, b in zip(y, p):
        c[int(a)][int(b)] += 1
    f = []
    for i in range(k):
        tp = c[i][i]; fp = sum(c[j][i] for j in range(k)) - tp; fn = sum(c[i]) - tp
        f.append(0. if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / k


_TEST = {}


def npz_check(npz):
    """Codex BV P1-3: the npz resolves to the read-only snapshot file (qa33_reg.SHD_NPZ_REAL) with the registered sha256; no write bit
    on the file, its folder or the folder above"""
    import stat
    if not npz or not os.path.isfile(npz):
        stop(f'{npz}: missing')
    rp = os.path.realpath(npz)
    if rp != REG.SHD_NPZ_REAL:
        stop(f'{npz}: resolves to {rp}, not the read-only snapshot {REG.SHD_NPZ_REAL}')
    if NPZ_SHA != REG.SHD_NPZ_SHA or sha256(rp) != NPZ_SHA:
        stop(f'{npz}: sha256 differs from the registered SHD npz')
    for q in (rp, os.path.dirname(rp), os.path.dirname(os.path.dirname(rp))):
        if os.stat(q).st_mode & 0o222:
            stop(f'{q}: has a write bit (mode {stat.filemode(os.stat(q).st_mode)}; the snapshot is read-only)')
    return rp


def load_test(npz):
    import numpy as np
    if npz in _TEST:
        return _TEST[npz]
    npz_check(npz)
    z = np.load(npz)
    yte, kte = np.asarray(z['y_test']), np.asarray(z['spk_test'])
    if yte.shape != (2264,) or sorted(set(yte.tolist())) != list(range(20)) or sorted(set(kte.tolist())) != list(range(12)):
        stop('npz test labels are not 0..19 or test speakers not 0..11')
    sub = dict(unseen45=np.isin(kte, (4, 5)), seen_train=~np.isin(kte, (4, 5, 9)), val_spk=kte == 9, spk4=kte == 4, spk5=kte == 5)
    if {k: int(sub[k].sum()) for k in SUBN} != SUBN:
        stop('npz test speaker subsets differ from 1840 / 381 / 43')
    _TEST[npz] = (yte, sub)
    return _TEST[npz]


_MAN = {}


def manifest():
    if not _MAN:
        if not os.path.isfile(MANIFEST):
            stop(f'missing {MANIFEST}')
        if sha256(MANIFEST) != MANIFEST_SHA:
            stop(f'{MANIFEST}: sha256 {sha256(MANIFEST)} (want the reviewed {MANIFEST_SHA})')
        m = json.load(open(MANIFEST))
        want_cond = set(NEWC) | {'gateF', 'gateD'}
        if (set(m) != {'note', 'runspec', 'base', 'cond'} or set(m['base']) != {'F', 'D'} or set(m['runspec']) != set(RUNSPEC)
                or set(m['cond']) != want_cond
                or any(set(v) != {'family'} | set(DELTA) for v in m['cond'].values())
                or any(set(b) & (set(DELTA) | set(RUNSPEC) | {'seed'}) for b in m['base'].values())):
            stop(f'{MANIFEST}: not the registered layout')
        _MAN.update(m)
    return _MAN


def same(g, v):
    """value and type (1.0 is not 1, True is not 1); lists element by element; a device by its string"""
    if isinstance(v, dict) and set(v) == {'__device__'}:
        return type(g).__name__ == 'device' and str(g) == v['__device__']
    if isinstance(v, list):
        return type(g) is list and len(g) == len(v) and all(same(a, b) for a, b in zip(g, v))
    if isinstance(v, dict):
        return type(g) is dict and set(g) == set(v) and all(same(g[k], v[k]) for k in v)
    return type(g) is type(v) and g == v


def expect_cfg(key, s, epoch=None):
    """(manifest want, hand-written subset) of cond entry key (a new condition or gateF / gateD), seed s"""
    m = manifest()
    e = dict(m['cond'][key])
    fam = e.pop('family')
    want = dict(m['base'][fam], **e, seed=int(s))
    c = {'gateF': 'F4', 'gateD': 'D4'}.get(key, key)
    _, th, pe, cz = PROP[c]
    ep = (1 if key.startswith('gate') else 50) if epoch is None else epoch
    hand = dict(CFG_COMMON, **CFG_FAM[fam], cond=fam, hippo_T=th, ssa_pe=int(pe), attn_causal=cz, epoch=ep, seed=int(s))
    if epoch is not None:
        want['epoch'] = epoch
    return want, hand, c


def cfg_problems(cfg, key, s, d, epoch=None):
    """config.pt of a run: exactly the manifest keys (base + cond entry + seed + runspec), base / delta values with their types, the
    hand-written subset (CFG_COMMON / CFG_FAM, independent of the manifest), and run-specific values that agree with the row d and its
    folder. epoch: the tests' override for the 1-epoch smoke runs (never given by the judge itself)"""
    want, hand, c = expect_cfg(key, s, epoch)
    bad = {}
    for k, v in list(want.items()) + list(hand.items()):
        if k not in cfg or not same(cfg[k], v):
            bad[k] = (cfg.get(k, '<missing>'), v)
    keys = set(want) | set(RUNSPEC)
    if set(cfg) != keys:
        bad['<keys>'] = sorted(set(cfg) ^ keys)[:8]
    run = dict(model_params=PARAMS[c][0], model_params_used=PARAMS[c][1], best_epoch=int(d['best_epoch']))
    for k, v in run.items():
        if not same(cfg.get(k), v):
            bad[k] = (cfg.get(k), v)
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


def tag_of(c):
    fam, th, pe, cz = PROP[c]
    return f'{fam}_pe{pe}' + (f'_ht{th}' if th != 4 else '') + ('_cz' if cz else '')


def parent_re(c, s, epochs):
    return (r'(\d{6})\+' + re.escape(f'{tag_of(c)}+seed{s}+model+myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128'
                                     f'+num_heads+8+alpha+0.0+mlp_ratios+1.0+epoch+{epochs}+lr+0.001+gating+attn'))


def base_name(c, s):
    """the run folder name config.py writes (_iso): T_h in xaT / ssaT, _nope without the bias, _cz for the mask"""
    fam, th, pe, cz = PROP[c]
    nope = '' if pe == '1' else '_nope'
    z = '_cz' if cz else ''
    if fam == 'F':
        return f'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT{th}{nope}_xaquery_ng1{z}_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
    return f'seed{s}_rec0_tau2.0_wmfull_ssaT{th}{nope}{z}_nalif_ts1_f0_wdx'


def run_hashes(rd, where):
    """log/run_hashes.sha256 (written by the run at its end): exactly RUN_HASH_FILES in order, each with the sha256 of the file now"""
    p = os.path.join(rd, 'log', 'run_hashes.sha256')
    if not os.path.isfile(p) or os.path.islink(p):
        stop(f'{where}: log/run_hashes.sha256 missing or linked')
    got = []
    for i, ln in enumerate(open(p), 1):
        m = re.fullmatch(r'([0-9a-f]{64})  (\S+)\n', ln)
        if not m:
            stop(f'{where}: run_hashes.sha256 line {i} is not "<sha256>  <file>"')
        got.append((m.group(2), m.group(1)))
    if [f for f, _ in got] != list(RUN_HASH_FILES):
        stop(f'{where}: run_hashes.sha256 lists {[f for f, _ in got][:4]}... (want the registered {len(RUN_HASH_FILES)} files in order)')
    bad = [f for f, h in got if sha256(os.path.join(rd, f)) != h]
    if bad:
        stop(f'{where}: files changed since the run recorded them (run_hashes.sha256): {bad[:4]}')
    return dict(got)


def attn_check(ao, c, where, rho, th):
    """attn_ops.csv (report only): the additions in q k^T and A v (binary keys / values: F's graded query x key spikes, D's query
    spikes x key spikes) and their energy (6 decimals); bounds: q k^T <= N x the non-zero keys (rho_k T_h N C), <= T_h heads N^2 d;
    A v <= N x the non-zero values; without the bias q k^T = 0 implies A v = 0 (zero scores). Estimates of the non-zero products, not
    the dense GPU operation count; under the causal mask q k^T counts the full product (the mask is applied after it)"""
    if ao['n'] != '2264':
        stop(f'{where}: attn_ops.csv n {ao["n"]}')
    tol = 5e-7 * OUTWARD + 1e-9
    qk, av, au = (fnum(ao, x, f'{where} attn_ops.csv') for x in AO_HEAD[1:])
    kmax = 100 * rho['k'] * th * NC * (1 + 1e-6) + 1e-6
    vmax = 100 * rho['v'] * th * NC * (1 + 1e-6) + 1e-6
    qkmax = th * 8 * 100 * 100 * 16 + 1e-6
    pe = PROP[c][2]
    if (min(qk, av, au) < 0 or qk > qkmax or qk > kmax or av > vmax or (pe == '0' and qk == 0 and av != 0)
            or abs(au - (qk + av) * 0.9e-6) > tol):
        stop(f'{where}: attn_ops.csv values (adds {qk} (bound {kmax:.1f}) / {av} (bound {vmax:.1f}), uJ {au})')
    if qk == 0 or av == 0:
        FLAGS.append(f'{where}: attention adds q k^T {qk} / A v {av} (zero recorded; report only)')
    return dict(qk_adds=qk, av_adds=av, attn_uJ=au)


def run_check(d, key, s, root, yte, sub, epoch=None):
    """one run folder (a new run: key = its condition; a gate run: key = gateF / gateD): root/SHD/<date>/<parent>/<base> exactly, a
    real folder; config.pt; the weights (KEYSIG, fixed LIF buffers, finite); final+result.csv / best_log_0.csv / best_epoch.txt /
    test_probs.npz / speaker_result.csv / neuron_energy.csv / attn_ops.csv / diag.csv with their registered headers and values; the run's
    own hash record. Returns (report values, manifest entry). epoch: the tests' override for the 1-epoch smoke runs"""
    import numpy as np
    import torch
    c = {'gateF': 'F4', 'gateD': 'D4'}.get(key, key)
    fam, th, pe, cz = PROP[c]
    E = (1 if key.startswith('gate') else 50) if epoch is None else epoch
    where = f'{key} seed {s}'
    rd = os.path.realpath(d['dir'])
    rel = os.path.relpath(rd, root).split(os.sep)
    if len(rel) != 4 or rel[0] != 'SHD' or not os.path.isdir(rd) or os.path.islink(d['dir']) or rd != os.path.abspath(d['dir']):
        stop(f'{where}: run folder {d["dir"]} is not a real folder log_root/SHD/<date>/<parent>/<base>')
    m = re.fullmatch(parent_re(c, s, E), rel[2])
    if not m or m.group(1) != rel[1] or rel[3] != base_name(c, s):
        stop(f'{where}: folder names {rel[2]} / {rel[3]} differ from the registered ones ({tag_of(c)} / {base_name(c, s)})')
    ms, lg = os.path.join(rd, 'model_state'), os.path.join(rd, 'log')
    cp, ck, bm = (os.path.join(ms, f) for f in ('config.pt', 'checkpoint.pth', 'best+model.pt'))
    for f_ in (ck, bm, cp):
        if not os.path.isfile(f_) or os.path.islink(f_) or os.path.getsize(f_) == 0:
            stop(f'{where}: {os.path.basename(f_)} missing / empty / linked')
    cfg = torch.load(cp, map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_problems(cfg, key, s, d, epoch)
    if bad:
        stop(f'{where}: config.pt differs from the registration: {dict(list(bad.items())[:6])}')
    fr = one_row(os.path.join(lg, 'final+result.csv'), FR_HEAD, where)
    if fr['weights'] != 'best' or fr['score'] != d['acc']:
        stop(f'{where}: final+result.csv weights={fr["weights"]} score={fr["score"]}')
    finite_cols(fr, where, 'final+result.csv', skip=('weights', 'rho_neo') if fam == 'D' else ('weights',))
    if any(fr[k] != d[k] for k in FR_SAME):
        stop(f'{where}: final+result.csv differs from the RESULT row in {[k for k in FR_SAME if fr[k] != d[k]][:6]}')
    bl = read_csv(os.path.join(lg, 'best_log_0.csv'), BL_HEAD, where)
    if [r.get('epoch') for r in bl] != [str(e) for e in range(E)]:
        stop(f'{where}: best_log_0.csv has {len(bl)} rows (want epochs 0..{E - 1})')
    va = [fnum(r, 'val_acc', f'{where} best_log_0.csv') for r in bl]
    first = max(range(E), key=lambda e: (va[e], -e))
    if first != int(d['best_epoch']) or bl[first]['val_acc'] != d['val_acc_best']:
        stop(f'{where}: best_epoch {d["best_epoch"]} / {d["val_acc_best"]} is not the first validation maximum ({first} / '
             f'{bl[first]["val_acc"]})')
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
    for kk, val in (('macro_f1', macro_f1(Y, p)), ('macro_f1_unseen45', macro_f1(Y[u], p[u]))):
        if abs(val - float(d[kk])) > 5e-7 * OUTWARD:
            stop(f'{where}: {kk} {d[kk]} not reproduced from test_probs.npz ({val:.6f})')
    sp = one_row(os.path.join(lg, 'speaker_result.csv'), SPK_HEAD, where)
    finite_cols(sp, where, 'speaker_result.csv')
    for a_, b_ in (('acc_all', 'acc'), ('n_all', 'n'), ('macro_f1_all', 'macro_f1'), ('acc_unseen45', 'acc_unseen45'),
                   ('macro_f1_unseen45', 'macro_f1_unseen45'), ('n_unseen45', 'n_unseen45'), ('acc_seen_train', 'acc_seen_train'),
                   ('n_seen_train', 'n_seen_train'), ('acc_val_spk', 'acc_val_spk'), ('n_val_spk', 'n_val_spk')):
        if sp.get(a_) != d[b_]:
            stop(f'{where}: speaker_result.csv {a_}={sp.get(a_)} (row {b_}={d[b_]})')
    for sk in ('spk4', 'spk5'):
        if sp.get(f'acc_{sk}') != f'{k[sk] / int(sub[sk].sum()):.6f}':
            stop(f'{where}: speaker_result.csv acc_{sk} not reproduced')
    ne = read_csv(os.path.join(lg, 'neuron_energy.csv'), NE_HEAD, where)
    if [r['module'] for r in ne] != NE_MODS[fam]:
        stop(f'{where}: neuron_energy.csv modules {[r["module"] for r in ne]} (want {NE_MODS[fam]})')
    for r in ne:
        finite_cols(r, where, 'neuron_energy.csv', skip=('module', 'kind', 'path'))
        for kk in ('rho', 'rho_syops'):
            if not 0 <= fnum(r, kk, f'{where} neuron_energy.csv') <= 1:
                stop(f'{where}: neuron_energy.csv {r["module"]} {kk}={r[kk]} outside [0, 1]')
    rho = {r['module']: float(r['rho']) for r in ne}
    at = attn_check(one_row(os.path.join(lg, 'attn_ops.csv'), AO_HEAD, where), c, where,
                    dict(k=rho[KLMOD], v=rho['data_block.0.ssa.v_lif.neuron']), th)
    dpath = os.path.join(lg, 'diag.csv')
    dg = read_csv(dpath, DIAG_HEAD[fam], where)
    if [r['epoch'] for r in dg] != [str(e) for e in range(-1, E)]:
        stop(f'{where}: diag.csv epochs (want -1..{E - 1})')
    for r in dg:
        for kk, v in r.items():
            if kk == 'epoch':
                continue
            miss = v in ('', 'nan', None)
            named = (r['epoch'] == '-1' and (kk.startswith('gnorm_') or kk in ('epoch_s', 'val_acc'))) or (fam == 'D' and kk == 'q_norm')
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
    for e in range(E):
        if abs(float(dg[e + 1]['val_acc']) - float(bl[e]['val_acc'])) > 1e-6 * OUTWARD:
            stop(f'{where}: diag.csv epoch {e} val_acc {dg[e + 1]["val_acc"]} differs from best_log_0.csv {bl[e]["val_acc"]}')
    # the tested weights = checkpoint.pth (the first best speaker-9 validation epoch); best+model.pt = the last epoch
    check_sd(torch.load(ck, map_location='cpu'), c, where, 'checkpoint.pth')
    check_sd(torch.load(bm, map_location='cpu'), c, where, 'best+model.pt')
    hs = run_hashes(rd, where)
    hw = {f: sha256(os.path.join(rd, f)) for f in WEIGHT_FILES}
    for f_ in ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt'):
        if hs[f_] != hw[f_]:
            stop(f'{where}: {f_} differs from the run hash record')
    ext = dict(spk4=k['spk4'] / int(sub['spk4'].sum()), spk5=k['spk5'] / int(sub['spk5'].sum()), attn=at, rho_k_test=rho[KLMOD])
    man = dict(dir=d['dir'], files={f: hw[f] for f in WEIGHT_FILES}, test_probs_sha256=sha256(tpp), run_hashes=hs)
    return ext, man


def artifacts(N, yte, sub, log_root):
    root = os.path.realpath(log_root)
    if os.path.basename(root) != MS:
        stop(f'--log_root {log_root} is not the main suite {MS}')
    seen, ext, man = {}, {}, {}
    for (c, s), d in sorted(N.items()):
        rd = os.path.realpath(d['dir'])
        if rd in seen:
            stop(f'{c} seed {s}: run folder shared with {seen[rd]}')
        seen[rd] = (c, s)
        ext[(c, s)], man[f'{c} seed {s}'] = run_check(d, c, s, root, yte, sub)
    return ext, man


def listed(f, su):
    """the weight-list file set (= scripts/qa33_driver.sh; the same rule as summarize_qa33_mitbih.listed): SHD suites *.pt / *.pth /
    run_hashes.sha256; MIT-BIH suites *.pt / *.pth / best_log_0.csv / final+result.csv / neuron_energy.csv"""
    if f.endswith(('.pt', '.pth')):
        return True
    if su in (REG.SHD_GATE, REG.SHD_MAIN):
        return f == 'run_hashes.sha256'
    return f in ('best_log_0.csv', 'final+result.csv', 'neuron_energy.csv')


def weight_list(path, suites_root):
    """the weight list the driver wrote right after stage 2 ("<sha256>  <path>" relative to the classification folder): N_WEIGHTS lines,
    each file listed once with its sha256 now; the list = the registered file set (listed) of the four qa33 suites + results/<REEVAL>"""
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
    found = {os.path.join(os.path.dirname(os.path.realpath(suites_root)), 'results', REG.REEVAL)}
    for su in SUITES:
        for dp, _, fs in os.walk(os.path.join(suites_root, su)):
            found |= {os.path.realpath(os.path.join(dp, f)) for f in fs if listed(f, su)}
    if found != set(L):
        stop(f'weight list != the registered file set of the four suites + the re-evaluation json: only listed '
             f'{sorted(set(L) - found)[:2]}, only on disk {sorted(found - set(L))[:2]}')
    bad = [p for p, h in sorted(L.items()) if not os.path.isfile(p) or sha256(p) != h]
    if bad:
        stop(f'weight files changed since the list was written: {bad[:3]}')
    return L


def weights_check(path, runs, suites_root):
    """runs = every SHD run this judge read (gates + main): their 4 files each are listed with the hashes the judge read, and the
    SHD part of the list is exactly these files"""
    L = weight_list(path, suites_root)
    want = {}
    for k, v in runs.items():
        for f_, h in v['files'].items():
            want[os.path.realpath(os.path.join(v['dir'], f_))] = (k, f_, h)
    bad = [f'{k}: {f_}' for p, (k, f_, h) in want.items() if L.get(p) != h]
    if bad:
        stop(f'weight list: files the judge read are not listed with the hash it read: {bad[:3]}')
    shd = {p for p in L if any(p.startswith(os.path.realpath(os.path.join(suites_root, su)) + os.sep) for su in (GS, MS))}
    if shd != set(want):
        stop(f'weight list: SHD files {len(shd)} != the {len(want)} files of the judged runs')
    return dict(files=len(L), shd_files=len(shd), sha256=sha256(path))


# ---------------------------------------------------------------------------------------------------------------- statistics
def rule(d):
    m = sum(d, Fraction(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = ('better' if (m >= Fraction(1, 2) and pos >= NEED) else 'worse' if (m <= -Fraction(1, 2) and neg >= NEED)
         else 'no clear difference')
    return m, pos, neg, v


def _bar(ok_acc, ex, corners, name, what):
    lim = Fraction(3, 2)
    b = 'pass' if (ok_acc and ex <= lim) else 'below'
    if ok_acc and any((r <= lim) != (ex <= lim) for r in corners):
        b = 'withheld'
        FLAGS.append(f'{name}: {what} within the energy rounding (ratio {float(ex):.6f})')
    return b


def gap(R, a, b, s):
    return Fraction(100 * (R[(a, s)]['_k'] - R[(b, s)]['_k']), 2264)


def energy_ratio(R, a, b):
    """exact mean syn energy ratio a / b with its two rounding corners (every energy moved by half its last printed digit)"""
    ea = [Fraction(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    eb = [Fraction(R[(b, s)]['syn_energy_uJ']) for s in SEEDS]
    ha = [half(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    hb = [half(R[(b, s)]['syn_energy_uJ']) for s in SEEDS]
    ex = sum(ea) / sum(eb)
    up = [sum(x + sg * y for x, y in zip(ea, ha)) / sum(x - sg * y for x, y in zip(eb, hb)) for sg in (1, -1)]
    return ex, up


def cmp_pair(R, a, b):
    """a - b on the exact test accuracy (%p); bar A on E_a / E_b, bar B on the inverse, at the ratio and both corners"""
    d = [gap(R, a, b, s) for s in SEEDS]
    m, pos, neg, v = rule(d)
    ex, up = energy_ratio(R, a, b)
    name = f'{a} - {b}'
    bar = _bar(m >= Fraction(1, 10), ex, up, name, 'bar A')
    bar_rev = _bar(-m >= Fraction(1, 10), 1 / ex, [1 / r for r in up], name, 'bar B')
    return dict(kind='pair', name=name, d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m), mean_exact=str(m), pos=pos,
                neg=neg, accuracy_verdict=v, energy_x=float(ex), energy_x_exact=str(ex), energy_x_corners=[float(r) for r in up],
                _ex=ex, _up=up, bar=bar, bar_rev=bar_rev)


def cmp_inter(R, p1, p2):
    """(a1 - b1) - (a2 - b2) seed by seed (exact); the 5-seed verdict only (no bar, no energy)"""
    (a1, b1), (a2, b2) = p1, p2
    d = [gap(R, a1, b1, s) - gap(R, a2, b2, s) for s in SEEDS]
    m, pos, neg, v = rule(d)
    return dict(kind='inter', name=f'({a1} - {b1}) - ({a2} - {b2})', d=[float(x) for x in d], d_exact=[str(x) for x in d],
                mean_d=float(m), mean_exact=str(m), pos=pos, neg=neg, accuracy_verdict=v)


def reading(c):
    """pair: shown / reversed from the verdict alone; for no clear difference the bars: bar only, reverse bar only, not shown, or 'bar
    withheld' (a bar within the energy rounding; the verdict stands). inter: shown / reversed / not shown"""
    v = c['accuracy_verdict']
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if c['kind'] == 'inter':
        return 'not shown'
    if 'withheld' in (c['bar'], c['bar_rev']):
        return 'bar withheld'
    return 'bar only' if c['bar'] == 'pass' else 'reverse bar only' if c['bar_rev'] == 'pass' else 'not shown'


def mac_ok(R, conds):
    """every row of the conditions has its registered MAC count (qa33_reg.SHD_MAC_M)"""
    return all(R[(c, s)]['MAC_op_M'] == MAC_REG[c] for c in conds for s in SEEDS)


def gaptext(c, gid):
    t = (f"{gid} {c['name']} {c['mean_d']:+.3f} %p ({c['pos']} seeds positive, {c['neg']} negative of 5), verdict "
         f"{c['accuracy_verdict']}, reading {reading(c)}")
    if c['kind'] == 'pair':
        t += f", energy A / B x{c['energy_x']:.4f}, bar A {c['bar']}, bar B {c['bar_rev']}"
    return t


def _lab(c, shown, reversed_, none):
    v = reading(c)
    return shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else
        ' (an adoption bar lies within the energy rounding: bar reading withheld; the accuracy verdict stands)' if v == 'bar withheld'
        else '')


def rep_label(C):
    a1 = C['A1']
    t = _lab(a1, f'{SETTING}, bias off: repetition helps F at the 5-seed rule (F at T_h 4 clearly above T_h 1)',
             f'{SETTING}, bias off: F at T_h 1 is clearly above F at T_h 4 (reversed: fewer hippocampus repetitions clearly better)',
             f'{SETTING}, bias off: no clear difference between F at T_h 4 and T_h 1 (not an equivalence)')
    beside = '; '.join(gaptext(C[g], g) for g in ('A1', 'A2', 'A3', 'A4', 'A9', 'A10') if g in C)
    return dict(result=reading(a1), text=f'{t} [{beside}; A9 / A10 are readings only (no label)]')


def th_cost_label(c, gid, th, ok_mac):
    """A1 / A2 = F4 - F<th>: the qa32 cost rule with roles swapped (the cheaper candidate is F<th>)"""
    v = c['accuracy_verdict']
    inv = [1 / c['_ex']] + [1 / r for r in c['_up']]                 # E(F<th>) / E(F4) at the ratio and both corners
    acc = 'no clear accuracy loss' if v != 'better' else 'T_h 4 clearly more accurate'
    cost = (f'T_h {th} cheaper' if all(r < 1 for r in inv) else f'T_h {th} not cheaper' if all(r >= 1 for r in inv)
            else 'within the energy rounding')
    if not ok_mac:
        cost = 'MAC count differs from the registered one'
        FLAGS.append(f'{gid} cost label: an F{th} / F4 MAC count differs from the registered {MAC_REG[f"F{th}"]} / {MAC_REG["F4"]} M '
                     '(cost part withheld)')
    elif cost == 'within the energy rounding':
        FLAGS.append(f'{gid} cost label: E(F{th}) / E(F4) {float(inv[0]):.6f} within the energy rounding')
    tail = (f" [{gaptext(c, gid)}; syops synaptic energy E(F{th}) / E(F4) x{float(inv[0]):.4f} (corners {float(inv[1]):.4f} / "
            f"{float(inv[2]):.4f}); bar A = T_h 4 >= +0.1 %p at <= 1.5x energy, bar B = T_h {th} >= +0.1 %p at <= 1.5x energy; attention "
            "products are not in syops (report only)]")
    s0 = f'{SETTING}, bias off'
    if v != 'better' and cost == f'T_h {th} cheaper':
        res, text = 'supported', (f'{s0}: F at T_h {th} is cheaper than F at T_h 4 in estimated synaptic energy without a clear accuracy '
                                  'loss (not an equivalence, non-inferiority or significance claim; one comparison on one task, a single '
                                  'fixed test set; the observed mean, the seed signs and both bars stand beside)')
    elif v == 'better':
        res, text = 'not supported (accuracy)', f'{s0}: not supported (accuracy): F at T_h 4 is clearly more accurate than at T_h {th}; cost part: {cost}'
    elif not ok_mac:
        res, text = 'withheld (MAC count)', (f'{s0}: withheld (MAC count): one of the 10 F{th} / F4 rows has a MAC count other than the '
                                             f'registered {MAC_REG[f"F{th}"]} / {MAC_REG["F4"]} M; the cause is looked at before any cost '
                                             f'reading; accuracy part: {acc}')
    elif cost == f'T_h {th} not cheaper':
        res, text = 'not supported (cost)', f'{s0}: not supported (cost): F at T_h {th} is not cheaper than at T_h 4; accuracy part: {acc}'
    else:
        res, text = 'withheld (cost)', (f'{s0}: withheld (cost): E(F{th}) / E(F4) crosses 1 within the energy rounding; accuracy part: '
                                        f'{acc}')
    return dict(result=res, accuracy_part=acc, cost_part=cost, text=text + tail)


def split_label(C):
    a7 = C['A7']
    r = reading(a7)
    res = {'shown': 'supported', 'reversed': 'against'}.get(r, 'not shown')
    t = {'supported': f"{SETTING}, bias off: supported: F's accuracy gap over D is clearly larger at T_h 1 than at T_h 4 (A7 interaction) -- F kept a larger advantage over D with fewer hippocampus repetitions; not evidence that repetitions are needed by F (A1 only compares F at T_h 4 and 1 under this protocol) and not a functional split of the two pathways",
         'against': f"{SETTING}, bias off: against: F's accuracy gap over D is clearly smaller at T_h 1 than at T_h 4 (A7 interaction) -- not evidence about the need for repetitions (A1 only compares F at T_h 4 and 1 under this protocol)",
         'not shown': f"{SETTING}, bias off: not shown: no clear change of F's gap over D between T_h 1 and T_h 4 (A7; not an equivalence)"}[res]
    return dict(result=res, text=f"{t} [{gaptext(a7, 'A7')}; beside: {gaptext(C['A5'], 'A5')}; {gaptext(C['A8'], 'A8')}]")


def result3(c):
    """Codex BV P1-6: a label result from the accuracy verdict alone: shown / reversed / not shown ('withheld' is kept in the allowed set
    for a verdict on a rounding boundary, which exact counts never produce); the reading and both bars are separate fields"""
    v = c['accuracy_verdict']
    return 'shown' if v == 'better' else 'reversed' if v == 'worse' else 'withheld' if v == 'withheld' else 'not shown'


def gapnote(inter, gid, part):
    r = reading(inter)
    t = ('clearly larger' if r == 'shown' else 'clearly smaller' if r == 'reversed' else 'no clear change (not an equivalence)')
    return (f"change of F's gap over D {part}: {gid} {r} -> {t}; a smaller gap is claimed only when {gid} is 'reversed' (a registered "
            "interaction), never from a 'not shown' pair")


def bias_label(C):
    b1 = C['B1']
    t = _lab(b1, f'{SETTING}, relative position bias on: F is clearly better than D (Fb - Db)',
             f'{SETTING}, relative position bias on: D is clearly better than F (Db above Fb)',
             f'{SETTING}, relative position bias on: no clear difference between F and D (not an equivalence)')
    beside = '; '.join(gaptext(C[g], g) for g in ('B2', 'B3', 'B4', 'B5'))
    note = (gapnote(C['B5'], 'B5', 'with the bias (B5 = B1 - (F4 - D4))') + '; which side moved: B3 (D with - without the bias) and B4 '
            '(F with - without), read separately')
    return dict(result=result3(b1), reading=reading(b1), bar=b1['bar'], bar_rev=b1['bar_rev'],
                text=f"{t} [{gaptext(b1, 'B1')}; beside: {beside}; {note}]")


def causal_label(C):
    c1 = C['C1']
    t = _lab(c1, f'{SETTING}, bias off: F (no mask) is clearly better than D with the causal attention mask (F4 - Dc)',
             f'{SETTING}, bias off: D with the causal attention mask (Dc) is clearly better than F (no mask)',
             f'{SETTING}, bias off: no clear difference between F (no mask) and D with the causal mask (Dc) (not an equivalence)')
    beside = '; '.join(gaptext(C[g], g) for g in ('C2', 'C3', 'C4', 'C5'))
    note = (gapnote(C['C5'], 'C5', 'when both use the mask (C5 = C4 - (F4 - D4))') + '; for C1 itself C1 - (F4 - D4) = -C2 (D\'s own '
            'mask effect); which side moved: C2 (D with - without the mask) and C3 (F with - without), read separately')
    return dict(result=result3(c1), reading=reading(c1), bar=c1['bar'], bar_rev=c1['bar_rev'],
                text=f"{t} [{gaptext(c1, 'C1')}; beside: {beside}; {note}]")


def labels_of(C, R):
    return dict(rep_label=rep_label(C), th1_cost_label=th_cost_label(C['A1'], 'A1', 1, mac_ok(R, ('F1', 'F4'))),
                th2_cost_label=th_cost_label(C['A2'], 'A2', 2, mac_ok(R, ('F2', 'F4'))), split_label=split_label(C),
                bias_label=bias_label(C), causal_label=causal_label(C))


def comparisons(R):
    C = {}
    for gid, kind, x, y in list(REG.SHD_CMP) + list(REG.CMP_AUX):
        C[gid] = cmp_pair(R, x, y) if kind == 'pair' else cmp_inter(R, x, y)
        C[gid]['reading'] = reading(C[gid])
    return C


def fmt(gid, c):
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = (f" | {c['energy_x']:.4f}x | {c['bar']} | {c['bar_rev']}" if c['kind'] == 'pair' else ' | (inter) | | ')
    return f"| {gid} {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['accuracy_verdict']}{e} | {reading(c)} |"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='')
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--npz', default=NPZ)
    ap.add_argument('--log_root', default='')
    ap.add_argument('--stored', default=STORED_RAW)
    ap.add_argument('--weights', default='', help='the weight list the driver wrote right after stage 2')
    ap.add_argument('--rows-only', dest='rows_only', action='store_true', help='rows only (tests; no label)')
    ap.add_argument('--no-code-check', dest='no_code', action='store_true', help=f'skip the git comparison with {BASE_SHA} (tests; no label)')
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--gate_raw', default='', help='the stage-1 gate raw.txt: a registered reading re-checks the gate')
    ap.add_argument('--gate_log_root', default='', help='--gate: the gate suite log folder (also check the gate run folders)')
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--ref', default=REF)
    return ap.parse_args(argv)


def build(a):
    """the SHD reading: returns (decision, manifest, markdown lines); writes nothing. Labels only in a registered reading"""
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if not a.raw:
        stop('--raw is required')
    if not a.rows_only and not (a.npz and a.log_root and a.gate_raw and a.weights):
        stop('a full reading needs --npz, --log_root, --gate_raw and --weights (--rows-only is for the judge tests only)')
    code = False
    if not a.no_code:
        code = registered_code(a.sha)
    g = None
    runs = {}
    if not a.rows_only:
        glr = os.path.join(os.path.dirname(os.path.realpath(a.log_root)), GS)
        with contextlib.redirect_stdout(io.StringIO()):
            g = gate(a.gate_raw, a.ref, a.sha, glr, a.npz)
        runs.update({f'{k} seed 42': v for k, v in g['artifacts'].items()})
    S = load_stored(a.stored)
    N = parse_new(a.raw, a.sha)
    R = {**S, **N}
    ext, man, wl = {}, {}, None
    if not a.rows_only:
        yte, sub = load_test(a.npz)
        ext, man = artifacts(N, yte, sub, a.log_root)
        if len(man) != len(NEWC) * len(SEEDS):
            stop(f'{len(man)} run folders checked (want {len(NEWC) * len(SEEDS)})')
        runs.update(man)
        wl = weights_check(a.weights, runs, os.path.dirname(os.path.realpath(a.log_root)))
    C = comparisons(R)
    registered = (not a.rows_only) and code is True
    if registered:
        labels = labels_of(C, R)
    else:
        nl = dict(result='none (not a registered reading)', text='not a registered reading: no label')
        labels = {k: dict(nl) for k in ('rep_label', 'th1_cost_label', 'th2_cost_label', 'split_label', 'bias_label', 'causal_label')}
    macs = {c: [R[(c, s)]['MAC_op_M'] for s in SEEDS] for c in STOREDC + NEWC}
    rep = {}
    for c, t in TWIN.items():
        ex, up = energy_ratio(R, c, t)
        rep[f'{c} / {t}'] = dict(energy_x=float(ex), energy_x_exact=str(ex), corners=[float(r) for r in up])
    Cj = {gid: {k: v for k, v in c.items() if not k.startswith('_')} for gid, c in C.items()}
    cells = {}
    for c in STOREDC + NEWC:
        cells[c] = dict(acc_per_seed=[100 * float(R[(c, s)]['acc']) for s in SEEDS], acc=st.mean(100 * float(R[(c, s)]['acc']) for s in SEEDS),
                        correct_per_seed=[R[(c, s)]['_k'] for s in SEEDS],
                        syn_energy_uJ_per_seed=[float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS],
                        syn_energy_uJ=st.mean(float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS), MAC_op_M=macs[c],
                        AC_op_M=st.mean(float(R[(c, s)]['AC_op_M']) for s in SEEDS),
                        rho_hippo_per_seed=[float(R[(c, s)]['rho_hippo']) for s in SEEDS],
                        rho_neo=None if PROP[c][0] == 'D' else st.mean(float(R[(c, s)]['rho_neo']) for s in SEEDS),
                        acc_unseen45=st.mean(100 * float(R[(c, s)]['acc_unseen45']) for s in SEEDS),
                        best_epoch=[int(R[(c, s)]['best_epoch']) for s in SEEDS], params=list(PARAMS[c]))
        if ext and c in NEWC:
            cells[c].update(attn_uJ_aux=st.mean(ext[(c, s)]['attn']['attn_uJ'] for s in SEEDS),
                            attn_per_seed={s: ext[(c, s)]['attn'] for s in SEEDS},
                            acc_spk4=st.mean(100 * ext[(c, s)]['spk4'] for s in SEEDS), acc_spk5=st.mean(100 * ext[(c, s)]['spk5'] for s in SEEDS))
    out = dict(registered_reading=registered, sha=a.sha, task='SHD',
               registration=dict(registered=registered, gate_passed=g is not None,
                                 gate=None if g is None else dict(rows=g['rows'], fields=g['fields'], dirs=g['dirs']),
                                 rows=len(N), artifacts=len(man), raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA,
                                 npz_sha256=NPZ_SHA if man else None, weights=wl, manifest_sha256=MANIFEST_SHA,
                                 code_checked=(f'--sha {a.sha} = tag {TAG} = HEAD, tracked code clean, code = {BASE_SHA} apart from the '
                                               'registered change' if code else 'no (--no-code-check: tests only, not a registered reading)'),
                                 tag=TAG, official='only with the driver line "ALL DONE" (judge rc 0 and the weight list re-checked after it)'),
               comparisons=Cj, readings={g_: C[g_]['reading'] for g_ in C}, verdicts={g_: C[g_]['accuracy_verdict'] for g_ in C},
               labels=labels, report_only=dict(energy_to_twin=rep, mac_registered=MAC_REG, mac_ok=dict(
                   th1=mac_ok(R, ('F1', 'F4')), th2=mac_ok(R, ('F2', 'F4')))),
               cells=cells, seeds=list(SEEDS))
    mf = dict(sha=a.sha, npz_sha256=NPZ_SHA, raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA, weights=wl, runs=runs) if man else None
    L = ['# qa33 SHD judge (parts A T_h 1 / 2, B relative position bias, C causal mask)', '',
         ('**NOT a registered reading** (' + ('rows only' if a.rows_only else 'no code check') + '): no label' if not registered else
          f'sha {a.sha} ({TAG}); code = {BASE_SHA} + the registered change; gate re-checked ({g["rows"]} rows, {g["fields"]} fields, both '
          f'run folders); artifacts verified ({len(man)} new runs); weight list {wl["files"]} files ({wl["shd_files"]} SHD) re-hashed; '
          f'stored qa30 rows sha256 {STORED_RAW_SHA[:12]}; key = official test accuracy (exact counts / 2,264, %p); tested weights = '
          'checkpoint.pth'), '',
         '| comparison A - B | per seed (%p; 42 / 7 / 2026 / 123 / 1024) | mean | + / - | verdict | energy A / B | bar A | bar B | reading |',
         '|---|---|---|---|---|---|---|---|---|']
    L += [fmt(gid, c) for gid, c in C.items()]
    L += ['', '## registered labels' if registered else '## labels (none: not a registered reading)', '']
    L += [f"- {k}: **{v['result']}** — {v['text']}" for k, v in labels.items()]
    L += ['', '## report only (no verdict)', '', '| condition / twin | mean syn energy ratio | corners |', '|---|---|---|']
    L += [f"| {k} | {v['energy_x']:.4f} | {v['corners'][0]:.4f} / {v['corners'][1]:.4f} |" for k, v in rep.items()]
    L += ['', '| cond | acc % per seed | acc % | syn uJ | MAC M per seed (registered) | rho_hippo per seed | params |',
          '|---|---|---|---|---|---|---|']
    for c, v in cells.items():
        L.append(f"| {c} | {' / '.join(f'{x:.2f}' for x in v['acc_per_seed'])} | {v['acc']:.2f} | {v['syn_energy_uJ']:.2f} | "
                 f"{' / '.join(v['MAC_op_M'])} ({MAC_REG[c]}) | {' / '.join(f'{x:.4f}' for x in v['rho_hippo_per_seed'])} | "
                 f"{v['params'][0]} / {v['params'][1]} |")
    L += ['', 'Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); q k^T and A v are not counted by syops (attn_ops.csv, report '
          'only; under the causal mask the q k^T count is of the full product). Interaction rows carry the 5-seed verdict only.', '',
          'flags: ' + ('; '.join(FLAGS) if FLAGS else 'none')]
    out['flags'] = list(FLAGS)
    return out, mf, L


def precheck(a):
    S = load_stored(a.stored)
    h = sha256(a.ref)
    if h != REF_SHA:
        stop(f'gate reference {a.ref}: sha256 {h} (want {REF_SHA})')
    load_test(a.npz)
    m = manifest()
    code = 'skipped (--no-code-check)' if a.no_code else registered_code(a.sha)
    print(f'PRECHECK PASS: stored rows {len(S)} (qa30 sha256 {STORED_RAW_SHA[:12]} / {STORED_SHA}), gate reference sha256 {REF_SHA[:12]}, '
          f'npz sha256 {NPZ_SHA[:12]}, config manifest base F {len(m["base"]["F"])} / D {len(m["base"]["D"])} keys, {len(m["cond"])} '
          f'cond entries (sha256 {MANIFEST_SHA[:12]}), code check {code}')
    return dict(stored=len(S))


def main(argv=None):
    a = parse_args(argv)
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if a.precheck:
        return precheck(a)
    if a.gate:
        return gate(a.raw, a.ref, a.sha, a.gate_log_root or None, a.npz)
    if not a.out:
        stop('--out is required')
    if os.path.exists(os.path.join(a.out, 'decision.json')):
        stop(f'{a.out} already holds a decision.json (an earlier reading is not overwritten)')
    ro = os.path.realpath(a.out)
    if (a.rows_only or a.no_code) and (ro == os.path.realpath(REG_OUT) or ro.startswith(os.path.realpath(REG_OUT) + os.sep)):
        stop(f'{a.out}: the registered output folder takes a registered reading only (no --rows-only / --no-code-check)')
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
