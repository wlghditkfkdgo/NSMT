"""MODI 2026-12-24 (qa32 / E34; pre-registered in docs/MODI_PROJECT_LOG.md). SHD judge of the key-from-membrane experiment
(scripts/qa32_driver.sh, run_shd_qa30.sh, train_shd_qa30.py; user request 12-24 item 3 "지난번에 제안한 key = membrane 실험: SpikeWeave처럼
Q와 K 둘 다 기억에서 만드는 graded 판이라, F가 그보다 싸고 정확도가 같으면 ①의 근거가 됩니다. => 진행"). The protocol, row checks, artifact checks
and gate are those of summarize_qa31_shd.py (same trainer, same RESULT fields); this judge adds the two key sources, reads the stored
qa30 and qa31 rows it compares with, and checks the code at the registering commit and the weight list itself (one task, no joint judge).

Protocol: SHD 10 ms x 1 s -> 100 tokens of 700 counts; training = official train without speaker 9 (7,329), validation = speaker 9
(827), checkpoint = best validation accuracy (earlier epoch on ties), the official test (2,264) once. Key = test accuracy (%p).
Seeds 42 / 7 / 2026 / 123 / 1024; no relative position bias (pe 0).
  F    pop LIF (na) memd query: q = BN(m), m = the last Neocortex layer's reset-before soma membrane (once per token, copied to the
       T_h = 4 steps); k = k_lif(BN(k_linear(hippocampus spikes))), v = hippocampus spikes          stored (qa30, 72a795f44)
  Km   k = BN(k_linear(m)) once per token on one copy, copied to the T_h steps (graded; k_lif not run) (--neo_key_mem graded)   new
  Kms  k = k_lif(the T_h copies of BN(k_linear(m))) (spikes) (--neo_key_mem lif)                                             new
  The query, the values and every other part are F's; k_linear / k_bn / k_lif are reused (no new parameter; parameter counts = F's).
  Q0 / Q1 / Q2 (qa31, a35181d8b), L / D / S (qa30)                                                     stored, report only
Registered comparisons (d_s = acc_A,s - acc_B,s in %p, exact count ratios): H1 F - Km (main), H2 Km - Kms (graded vs spike membrane
key; positive = graded better), H3 F - Kms. Report only (per-seed gaps, mean, sign counts, energy ratio; no verdict / bar / reading):
Km / Kms - Q0 / Q1 / Q2 / L / D / S, and the speaker-4/5 and macro-F1 gaps of H1 - H3.
accuracy_verdict: better = mean >= +0.5 and >= 4 of 5 seeds positive; worse = mean <= -0.5 and >= 4 of 5 negative; else no clear
difference (exact, never on a rounding boundary). Bars (separate adoption indicators): bar A = mean >= +0.1 and mean syn energy A / B
<= 1.5; bar B (reverse) = mean <= -0.1 and B / A <= 1.5; a bar that flips with the energies moved by half their last printed digit is
'withheld'. Reading: shown (better), reversed (worse); for no clear difference: bar only, reverse bar only, bar withheld, not shown.
Contribution-1 cost label (H1): 'supported' = "F cheaper without a clear accuracy loss" only if the H1 verdict is not 'worse' AND the
mean syops synaptic energy of F is below K_m's (F / Km < 1, also at every rounding corner); otherwise 'not supported (accuracy)' (H1
worse: K_m clearly more accurate), 'not supported (cost)' (F / Km >= 1 at every corner) or 'withheld (cost)' (the ratio crosses 1
within the energy rounding). Never an equivalence. Judged energy = syops; the attention products q k^T and A v are report only:
graded q x graded k (Km) = MACs (4.6 pJ), counted as implemented (x T_h) and once per token pair (the first T_h step; q and k are the
same at every step); graded q x binary k (F, Kms) = additions (0.9 pJ; Kms has no 'once' value: its key spikes differ between steps).
The counts estimate the non-zero products, not the dense GPU operations. Codex BQ (plan audit) additions: the text of the cost label
always gives the mean gap, seed signs and reading (and a passed reverse bar B); a new row whose MAC count is not the registered
47.0886 M withholds the cost part (MAC_REG; the K_m MAC-only energy vs the F mean is reported as the structure of the cost part);
energy ratios and corners are exact Fractions; labels exist only in a registered reading (--sha = the tag commit = HEAD, tracked code
clean, code_same; full artifacts); the official reading is the driver's run that ends with "ALL DONE".
K_ms key activity (registered low-activity warning for H2 / H3): the key-LIF firing of the tested weights (diag.csv column
fr:data_block.0.ssa.k_lif.neuron, the first 256 validation samples, 'testing' mode, 6 significant digits) >= 0.001 in every seed ->
pass; otherwise 'low activity': the H2 / H3 labels are withheld (the numbers stand; not a proof of silence). Report only: the K_ms
key-LIF test firing (neuron_energy.csv rho of data_block.0.ssa.k_lif.neuron).
Fail-closed (Stop, exit 2): the code at --sha = BASE_SHA apart from the registered training files (with the reviewed contents
TRAIN_BLOBS) and the registered non-training files; the qa30 row checks on every row (new and stored), the stored files = their
registered sha256 and sha, the new rows exactly Km / Kms x 5 seeds with the registered sha, parameter counts and spiking-layer counts;
(registered reading) the gate re-checked (--gate_raw), the artifacts of every new run (folder names, config.pt = the full manifest
qa32_shd_config_manifest.json + run-specific keys = the row / folder, checkpoint.pth and best+model.pt = the registered state-dict
signature (= F's; finite values), the exact headers of final+result.csv / best_log_0.csv / speaker_result.csv / attn_ops.csv /
diag.csv / neuron_energy.csv (no repeated column), test_probs.npz reproducing the counts, diag validation accuracy = the epoch log,
firing and silent fractions in [0, 1], the attention counts consistent with their energies), and the weight list (--weights, written
by the driver right after stage 2): every listed file has its listed sha256, the list = every .pt / .pth and log/run_hashes.sha256 of
the gate and main suites (44 files), and every weight file and hash record the judge reads is listed with the hash it read; each run's
own hash record (log/run_hashes.sha256, written by the trainer at its end: the tested checkpoint bytes and every artifact) = the files;
fixed key-LIF buffers (tau 2, b 1); attention counts within the bounds from the key / value firing.
Gate (--gate): the new rows are exactly {(F, 0, 42)} with epochs 1 and equal the committed qa30 smoke row in the 35 fields other than
time_s / sha / dir; with --gate_log_root (the driver; a registered reading) also the gate run folder, config, weights, files and its
hash record. --precheck: the stored rows, the gate reference, the stored qa30 decision file, the config manifest and the code.
usage (classification folder):
  python summarize_qa32_shd.py --raw R --sha S --out O --npz N --log_root L --gate_raw G --weights W
  python summarize_qa32_shd.py --gate --raw G --ref results/flif-v1-shd-qa30-smoke/raw.txt --sha S [--gate_log_root log/flif-v1-shd-qa32-gate]
  python summarize_qa32_shd.py --precheck --sha S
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
SEEDS = ('42', '7', '2026', '123', '1024')
NEWC = ('Km', 'Kms')
OLDC = ('F', 'M', 'S', 'P', 'L', 'D')                                 # the stored qa30 file (all parsed; F / L / D / S used)
Q31C = ('Q0', 'Q1', 'Q2')                                            # the stored qa31 SHD file (report only)
CONDS = OLDC + Q31C + NEWC
KMEM = {'Km': 'graded', 'Kms': 'lif'}
NEED = 4
KEYS = ('exp dataset cond pe seed epochs epochs_run acc macro_f1 n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
        'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
        'acc_unseen45 macro_f1_unseen45 n_unseen45 acc_seen_train n_seen_train acc_val_spk n_val_spk best_epoch val_acc_best params '
        'params_used time_s sha dir').split()
FIXED = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', pe='0', epochs='50', epochs_run='50', n='2264', n_unseen45='1840',
             n_seen_train='381', n_val_spk='43')
NVAL = 827
SUBN = dict(unseen45=1840, seen_train=381, val_spk=43)
# registered parameter counts (created / used without the weak decoder): qa30's, qa31's, and Km = Kms = F (k_linear / k_bn / k_lif
# reused; measured from the built models, check_qa32_build.py b2, and the smoke rows)
PARAMS = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
          'D': (192256, 192256), 'Q0': (406528, 316928), 'Q1': (455680, 366080), 'Q2': (455680, 366080), 'Km': (390144, 300544),
          'Kms': (390144, 300544)}
# spiking layers counted by syops (smoke rows): Km's k_lif is never run (graded keys) -> 9; Kms runs it -> 10
NLAYERS = dict(F=10, M=10, S=10, P=10, L=10, D=8, Q0=10, Q1=10, Q2=11, Km=9, Kms=10)
E_AC, E_MAC = 0.9, 4.6
ENERGY = ('syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ')
UNIT = ('acc', 'macro_f1', 'syops_firing_rate', 'rho_hippo', 'acc_unseen45', 'macro_f1_unseen45', 'acc_seen_train', 'acc_val_spk',
        'val_acc_best')
OUTWARD = 1 + 1e-6
NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
STORED_RAW = os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'raw.txt')
STORED_RAW_SHA = '2da96542e1ea190d3c27f38b8656d64387b30fa74c56faaef4e6a4bc1f722cb2'   # = qa30 manifest.json raw_sha256
STORED_SHA = '72a795f44'
STORED31_RAW = os.path.join(HERE, 'results', 'flif-v1-shd-qa31', 'raw.txt')
STORED31_RAW_SHA = '4b4f4b18ca94881f341f72d75cb386451245819e844211f99aafb0a15feacef6'  # = qa31 SHD manifest.json raw_sha256
STORED31_SHA = 'a35181d8b'
# the committed qa30 decision file: F's mean attention energy (attn_uJ_aux, report only, for the attention-inclusive ratios)
STORED_DEC = os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'decision.json')
STORED_DEC_SHA = '7e2b2014267caa74cfe29ca474dbbdd0141cfb1baa59a9fa240e7d46ea6ee626'
REF_SHA = 'a938342727f3936527856a556b13d1f4191603b3220189b27ea351151cbc00bb'          # the committed qa30 smoke rows
REF_KEYS = {('F', '0', '42'), ('D', '0', '42'), ('M', '0', '42'), ('P', '0', '42'), ('S', '0', '42'), ('L', '0', '42'), ('F', '1', '42')}
GATE_KEYS = {('F', '0', '42')}
GATE_SKIP = ('time_s', 'sha', 'dir')
GATE_PARAMS = {('F', '0'): PARAMS['F']}
KACT = 0.001                                                         # K_ms key activity: best-epoch key-LIF firing >= 0.1 %
# Codex BQ P1-2 / P2-4: the MAC count syops gives Km / Kms (smoke rows): F's 45.5270 + k_linear on the membrane once per token
# (128 x 128 x 100 = +1.6384 M) - k_bn on one copy instead of four (3 x 100 x 128 x 2 = -0.0768 M) = 47.0886 M. It does not depend on
# firing; a new row with another value withholds the cost label (the cause is looked at before any cost reading).
MAC_REG = {'Km': '47.0886', 'Kms': '47.0886', 'F': '45.5270'}
PARENT = (r'(\d{6})\+{c}_pe0\+seed{s}\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
          r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+50\+lr\+0\.001\+gating\+attn')
BASE = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1' + x + '_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
        for c, x in dict(Km='_nkm', Kms='_nkms').items()}
CFG_COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0,
                  alpha=0.0, tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4,
                  wd_exclude_1d=1, epoch=50, hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False,
                  model='myModel', ssa_pe=0, num_classes=20, num_channels=700, seq_len=100, time_num_layers=2,
                  neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0)
CFG_NEO = dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
               neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
CFG = {c: dict(CFG_NEO, neo_key_mem=k) for c, k in KMEM.items()}
CFG_DEFAULT = dict(neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform='none')
FLAGS = []
MANIFEST = os.path.join(HERE, 'qa32_shd_config_manifest.json')
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
           'best_val_acc')
KLCOL = 'fr:data_block.0.ssa.k_lif.neuron'
DIAG_HEAD = ['epoch', 'fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron',
             'fr:time_block.Mem.1.lif.neuron', KLCOL, 'fr:data_block.0.ssa.v_lif.neuron',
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
# attention counts (train_shd_qa30.attention_ops): Km = graded q x graded k MACs (as run, x T_h, and once = the first step) + A v adds;
# Kms = graded q x binary k additions + A v adds (= F's header)
AO_HEAD = dict(Km=['n', 'qk_mac_per_sample', 'qk_mac_once_per_sample', 'av_adds_per_sample', 'attn_uJ', 'attn_uJ_once'],
               Kms=['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'], F=['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'])
NNZ = 4 * 100 * 128                                                   # T_h x N x C key / value entries per sample (x rho = non-zero ones)
QK_MAX = 4 * 8 * 100 * 100 * 16                                      # T_h x heads x N x N x head dim per sample (5,120,000)
TH = 4
NE_HEAD = ['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J']
KLMOD = 'data_block.0.ssa.k_lif.neuron'
NE_MODS = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron',
           'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
           'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron']   # the smoke files (Kms)
# sha256 of the sorted "key:shape:dtype" lines of the state dict (checkpoint.pth and best+model.pt): Km / Kms reuse every F tensor, so
# their signature is F's (1-epoch smoke runs at the registering code; = the qa31 F signature). It does not tell Km from F or Kms:
# config.pt (neo_key_mem, cond) and the folder name do.
KEYSIG = {c: '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b' for c in ('F',) + NEWC}
KLIF_KEYS = ['data_block.0.ssa.k_lif.neuron.b', 'data_block.0.ssa.k_lif.neuron.tau']
KLIF_VAL = {'data_block.0.ssa.k_lif.neuron.b': [1.0] * 4, 'data_block.0.ssa.k_lif.neuron.tau': [2.0]}   # fixed buffers (Codex BQ P1-4)
# the run's own hash record (train_shd_qa30.write_run_hashes; independent copy of its file list and order; Codex BQ P1-4)
RUN_HASH_FILES = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
                  'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv',
                  'log/attn_ops.csv', 'log/neuron_energy.csv')
# the gate run (F seed 42, 1 epoch; the F folder names of the qa30 smoke run)
GATE_PARENT = (r'(\d{6})\+F_pe0\+seed42\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
               r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+1\+lr\+0\.001\+gating\+attn')
GATE_BASE = 'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
MANIFEST_SHA = 'ca63289b5c0610375ded65c012afa674bca1d03fe60617dfd7f0cef3d9b67b35'   # the reviewed manifest (Codex BQ P2-6)
SETTING = 'SHD, 100 tokens, relative position bias off'
# ------------------------------------------------------------------------------------------------- code at the registering commit
BASE_SHA = 'f8baf6425'            # the branch tip the registration commit sits on (its code = 34da309de, qa31 results; the one
#                                   commit between them, f8baf6425, changed docs/MODI_PROJECT_LOG.md only)
TAG = 'exp/nsmt-flif-neo-20261224-qa32-prereg'
GS, MS = 'flif-v1-shd-qa32-gate', 'flif-v1-shd-qa32'
NWEIGHTS = 44                                                        # (1 gate + 10 main runs) x (config.pt, checkpoint.pth, best+model.pt,
#                                                                      log/run_hashes.sha256)
REG_OUT = os.path.join(HERE, 'results', MS)                          # the registered output folder (registered readings only)
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'layers.py', 'model.py', 'config.py', 'load_model.py', 'train_shd_qa30.py', 'scripts/run_shd_qa30.sh')}
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'summarize_qa32_shd.py', 'test_summarize_qa32_shd.py', 'check_qa32_build.py', 'make_qa32_manifest.py', 'qa32_shd_config_manifest.json',
    'scripts/qa32_driver.sh', 'scripts/check_qa32_cmd.sh')}
REG_DOCS = {'docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md'}
# git blob ids of the TRAIN_CHANGED files as reviewed (written by `git hash-object` on the dev worktree before the registration commit)
TRAIN_BLOBS = {
    'NSMT/nsmt_flif_v1/classification/layers.py': '4edc68c72c00a42c3c968ad94b85b76cfd767adb',
    'NSMT/nsmt_flif_v1/classification/model.py': '6c08beb6fb068107eecb98b44942c8084a68509e',
    'NSMT/nsmt_flif_v1/classification/config.py': 'a9420a7c1f36fc7d298b909f7252d67225042104',
    'NSMT/nsmt_flif_v1/classification/load_model.py': '8ceb3bc23afa7e0c9e1341d1547e5050391ced60',
    'NSMT/nsmt_flif_v1/classification/train_shd_qa30.py': '08ec2e2880d339c429af521f9b24c837c18bc801',
    'NSMT/nsmt_flif_v1/classification/scripts/run_shd_qa30.sh': 'f04189161edded12963d7ba4551a0e9d4ec5a22b',
}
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


def registered_code(sha):
    """Codex BQ P1-3: a registered reading runs at the registration: --sha = the commit of TAG = HEAD of this checkout, the tracked code
    below NSMT/nsmt_flif_v1 and NSMT/scripts unchanged from HEAD, and that code = BASE_SHA + the registered change (code_same)"""
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()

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
    """half of the last printed digit of sv, exact (Codex BQ P3-1: a Fraction, no outward factor)"""
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return Fraction(1, 2) * Fraction(10) ** (int(m.group(3) or 0) - len(m.group(2) or ''))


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


def load_stored(path, path31):
    h = sha256(path)
    if h != STORED_RAW_SHA:
        stop(f'stored rows {path}: sha256 {h} (want {STORED_RAW_SHA})')
    h = sha256(path31)
    if h != STORED31_RAW_SHA:
        stop(f'stored qa31 rows {path31}: sha256 {h} (want {STORED31_RAW_SHA})')
    return {**parse(path, OLDC, STORED_SHA, 'stored qa30'), **parse(path31, Q31C, STORED31_SHA, 'stored qa31')}


def stored_attn(path):
    """F's mean attention energy over the 5 stored qa30 runs (attn_uJ_aux of the committed qa30 decision file; report only)"""
    h = sha256(path)
    if h != STORED_DEC_SHA:
        stop(f'stored qa30 decision {path}: sha256 {h} (want {STORED_DEC_SHA})')
    v = json.load(open(path))['cells']['F']['attn_uJ_aux']
    if type(v) is not float or not (math.isfinite(v) and v > 0):
        stop(f'stored qa30 decision: F attn_uJ_aux {v}')
    return v


# ---------------------------------------------------------------------------------------------------------------- gate
def gate(raw, ref, sha, glr=None):
    """the gate rows = the committed smoke row (35 fields); glr (the gate suite's log root; the driver and a registered reading give it):
    also the gate run's folder, config, files, weights and its own hash record (Codex BQ P1-4)"""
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
    ga = gate_artifacts(G[('F', '0', '42')], glr) if glr else None
    print(f'gate PASS: {len(G)} rows {sorted(G)}, {len(fields)} fields each equal to the committed smoke rows (reference sha256 '
          f'{REF_SHA[:12]}, run sha {sha})' + (f'; gate run folder, config, files and weights checked ({ga["files"]} hashed files)'
                                               if ga else '; gate run folder not checked (no --gate_log_root)'))
    return dict(rows=len(G), fields=len(fields), dir=G[('F', '0', '42')]['dir'], artifacts=ga)


def gate_artifacts(d, glr):
    """the gate run (F seed 42, 1 epoch): log_root/SHD/<date>/<F parent, epoch 1>/<F base>; config.pt = the manifest with epoch 1, cond F,
    neo_key_mem 'none' and the hand subset; checkpoint.pth / best+model.pt = F's model (signature, finite, fixed key-LIF buffers);
    final+result.csv = the row; best_log_0.csv one epoch; the registered headers of attn_ops / diag / neuron_energy; the run's own hash
    record = the files"""
    import torch
    where = 'gate F seed 42'
    root = os.path.realpath(glr)
    if os.path.basename(root) != GS:
        stop(f'{where}: --gate_log_root {glr} is not the gate suite {GS}')
    rd = os.path.realpath(d['dir'])
    rel = os.path.relpath(rd, root).split(os.sep)
    if len(rel) != 4 or rel[0] != 'SHD' or not os.path.isdir(rd) or os.path.islink(d['dir']):
        stop(f'{where}: run folder {d["dir"]} is not gate_log_root/SHD/<date>/<parent>/<base>')
    m = re.fullmatch(GATE_PARENT, rel[2])
    if not m or m.group(1) != rel[1] or rel[3] != GATE_BASE:
        stop(f'{where}: folder names {rel[2]} / {rel[3]} differ from the registered F gate folder')
    ms, lg = os.path.join(rd, 'model_state'), os.path.join(rd, 'log')
    cfg = torch.load(os.path.join(ms, 'config.pt'), map_location='cpu')
    mb = manifest()
    want = dict(mb['base'], epoch=1, seed=42, cond='F', neo_key_mem='none')
    hand = dict(CFG_COMMON, epoch=1, **CFG_NEO, neo_key_mem='none', **CFG_DEFAULT)
    bad = {k: (cfg.get(k, '<missing>'), v) for k, v in list(want.items()) + list(hand.items()) if k not in cfg or not same(cfg[k], v)}
    if set(cfg) != set(want) | set(RUNSPEC):
        bad['<keys>'] = sorted(set(cfg) ^ (set(want) | set(RUNSPEC)))[:8]
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    if not same(cfg.get('model_params'), PARAMS['F'][0]) or not same(cfg.get('model_params_used'), PARAMS['F'][1]) \
            or not same(cfg.get('best_epoch'), int(d['best_epoch'])):
        bad['run'] = (cfg.get('model_params'), cfg.get('model_params_used'), cfg.get('best_epoch'))
    if bad:
        stop(f'{where}: config.pt differs from the registered gate run: {bad}')
    for f_ in ('checkpoint.pth', 'best+model.pt'):
        check_sd(torch.load(os.path.join(ms, f_), map_location='cpu'), 'F', where, f_)
    fr = one_row(os.path.join(lg, 'final+result.csv'), FR_HEAD, where)
    if fr['weights'] != 'best' or fr['score'] != d['acc'] or any(fr[k] != d[k] for k in FR_SAME):
        stop(f'{where}: final+result.csv differs from the gate row')
    finite_cols(fr, where, 'final+result.csv', skip=('weights',))
    bl = read_csv(os.path.join(lg, 'best_log_0.csv'), BL_HEAD, where)
    if [r.get('epoch') for r in bl] != ['0'] or bl[0]['val_acc'] != d['val_acc_best'] or d['best_epoch'] != '0':
        stop(f'{where}: best_log_0.csv is not one epoch with the row validation accuracy')
    ne = read_csv(os.path.join(lg, 'neuron_energy.csv'), NE_HEAD, where)
    if [r['module'] for r in ne] != ne_mods('F'):
        stop(f'{where}: neuron_energy.csv modules {[r["module"] for r in ne]}')
    for r in ne:
        finite_cols(r, where, 'neuron_energy.csv', skip=('module', 'kind', 'path'))
    attn_check(one_row(os.path.join(lg, 'attn_ops.csv'), AO_HEAD['F'], where), 'F', where, rhos(ne))
    dg = read_csv(os.path.join(lg, 'diag.csv'), diag_head('F'), where)
    if [r['epoch'] for r in dg] != ['-1', '0']:
        stop(f'{where}: diag.csv epochs (want -1, 0)')
    hs = run_hashes(rd, where)
    return dict(files=len(hs), run_hashes_sha256=sha256(os.path.join(lg, 'run_hashes.sha256')), dir=d['dir'])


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
    """the state dict is the registered model of condition c (key / shape / dtype signature = F's; the key-LIF buffers are F's own),
    every floating tensor finite"""
    import torch
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: {what} is not a state dict of tensors')
    if sd_sig(sd) != KEYSIG[c]:
        stop(f'{where}: {what} keys / shapes / dtypes are not the registered {c} model ({len(sd)} tensors)')
    if sorted(k for k in sd if 'k_lif' in k) != KLIF_KEYS or any('q_lif' in k or 'q_linear' in k for k in sd):
        stop(f'{where}: {what} key-LIF / query tensors are not F\'s')
    if any(sd[k].dtype != torch.float32 or sd[k].reshape(-1).tolist() != v for k, v in KLIF_VAL.items()):
        stop(f'{where}: {what} key-LIF buffers tau / b are not the fixed values (tau 2, b 1)')
    bad = [k for k, v in sd.items() if v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:
        stop(f'{where}: {what} non-finite values in {bad[:4]}')


def finite_cols(r, where, name, skip=()):
    """every column of a csv row (but skip) is a finite number (Codex BQ P3-4)"""
    for k, v in r.items():
        if k in skip:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            stop(f'{where}: {name} {k}={v} is not a number')
        if not math.isfinite(fv):
            stop(f'{where}: {name} {k}={v} is not finite')


def rhos(ne):
    """test-set firing (rho) of the key and value LIF from neuron_energy.csv (the key LIF absent for Km)"""
    d = {r['module']: float(r['rho']) for r in ne}
    return dict(k=d.get(KLMOD), v=d['data_block.0.ssa.v_lif.neuron'])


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
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'cond', 'neo_key_mem'} \
                or set(m['runspec']) != set(RUNSPEC) or set(m['base']) & (set(m['delta']) | set(m['runspec'])):
            stop(f'{MANIFEST}: not the registered layout')
        if sha256(MANIFEST) != MANIFEST_SHA:                           # Codex BQ P2-6: the reviewed manifest, every value
            stop(f'{MANIFEST}: sha256 {sha256(MANIFEST)} (want the reviewed {MANIFEST_SHA})')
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
    want = dict(m['base'], seed=int(s), cond=c, neo_key_mem=KMEM[c])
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


def diag_head(c):
    return [h for h in DIAG_HEAD if h != KLCOL or c != 'Km']


def ne_mods(c):
    return [m for m in NE_MODS if m != KLMOD or c != 'Km']


def attn_check(ao, c, where, rho):
    """the attention counts of attn_ops.csv (report only) and their energies (6 decimals). The counts are estimates of the non-zero
    products over the T_h steps (both operands non-zero), not the dense GPU operation count (Codex BQ P2-3). Km: graded x graded MACs
    as run = T_h x the first step (q and k are the same at every step), <= T_h heads N^2 d per sample; F / Kms: additions (binary keys;
    the key spikes differ between steps, no 'once' value). Every condition: q k^T <= N x the non-zero keys (rho_k T_h N C) for binary
    keys, A v <= N x the non-zero values (rho_v T_h N C), and q k^T = 0 implies A v = 0 (no relative bias: zero scores)"""
    if ao['n'] != '2264':
        stop(f'{where}: attn_ops.csv n {ao["n"]}')
    tol = 5e-7 * OUTWARD + 1e-9
    vmax = 100 * rho['v'] * NNZ * (1 + 1e-6) + 1e-6
    if c == 'Km':
        qk, q0, av, au, a0 = (fnum(ao, x, f'{where} attn_ops.csv') for x in AO_HEAD['Km'][1:])
        if (min(qk, q0, av, au, a0) < 0 or qk > QK_MAX + 1e-6 or abs(qk - TH * q0) > 1e-6 * max(1., qk) or av > vmax
                or (qk == 0 and av != 0) or abs(au - (qk * 4.6e-6 + av * 0.9e-6)) > tol or abs(a0 - (q0 * 4.6e-6 + av * 0.9e-6)) > tol):
            stop(f'{where}: attn_ops.csv K_m values (MAC {qk} / once {q0}, adds {av} (bound {vmax:.1f}), uJ {au} / {a0})')
        if qk == 0 or av == 0:
            FLAGS.append(f'{where}: attention products q k^T {qk} / A v {av} (zero recorded; report only)')
        return dict(qk_mac=qk, qk_mac_once=q0, av_adds=av, attn_uJ=au, attn_uJ_once=a0)
    qk, av, au = (fnum(ao, x, f'{where} attn_ops.csv') for x in AO_HEAD[c][1:])
    kmax = 100 * rho['k'] * NNZ * (1 + 1e-6) + 1e-6
    if (min(qk, av, au) < 0 or qk > QK_MAX + 1e-6 or qk > kmax or av > vmax or (qk == 0 and av != 0)
            or abs(au - (qk + av) * 0.9e-6) > tol):
        stop(f'{where}: attn_ops.csv {c} values (adds {qk} (bound {kmax:.1f}) / {av} (bound {vmax:.1f}), uJ {au})')
    if qk == 0 or av == 0:
        FLAGS.append(f'{where}: attention adds q k^T {qk} / A v {av} (zero recorded; report only)')
    return dict(qk_adds=qk, av_adds=av, attn_uJ=au, attn_uJ_once=None)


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
        cp = os.path.join(ms, 'config.pt')
        cfg = torch.load(cp, map_location='cpu')
        bad = cfg_problems(cfg, c, s, d)
        if bad:
            stop(f'{where}: config.pt differs from the registration: {bad}')
        ck = os.path.join(ms, 'checkpoint.pth')
        bm = os.path.join(ms, 'best+model.pt')
        for f_ in (ck, bm, cp):
            if not os.path.isfile(f_) or os.path.islink(f_) or os.path.getsize(f_) == 0:
                stop(f'{where}: {os.path.basename(f_)} missing / empty / linked')
        fr = one_row(os.path.join(lg, 'final+result.csv'), FR_HEAD, where)
        if fr['weights'] != 'best' or fr['score'] != d['acc']:
            stop(f'{where}: final+result.csv weights={fr["weights"]} score={fr["score"]}')
        finite_cols(fr, where, 'final+result.csv', skip=('weights',))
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
        if [r['module'] for r in ne] != ne_mods(c):
            stop(f'{where}: neuron_energy.csv modules {[r["module"] for r in ne]} (want {ne_mods(c)})')
        for r in ne:
            finite_cols(r, where, 'neuron_energy.csv', skip=('module', 'kind', 'path'))
            for kk in ('rho', 'rho_syops'):
                if not 0 <= fnum(r, kk, f'{where} neuron_energy.csv') <= 1:
                    stop(f'{where}: neuron_energy.csv {r["module"]} {kk}={r[kk]} outside [0, 1]')
        at = attn_check(one_row(os.path.join(lg, 'attn_ops.csv'), AO_HEAD[c], where), c, where, rhos(ne))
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
        for e in range(50):                                   # the diag validation accuracy = the epoch log (.6g vs .6f)
            if abs(float(dg[e + 1]['val_acc']) - float(bl[e]['val_acc'])) > 1e-6 * OUTWARD:
                stop(f'{where}: diag.csv epoch {e} val_acc {dg[e + 1]["val_acc"]} differs from best_log_0.csv {bl[e]["val_acc"]}')
        brow, r0 = dg[int(d['best_epoch']) + 1], dg[0]
        e = dict(spk4=k['spk4'] / int(sub['spk4'].sum()), spk5=k['spk5'] / int(sub['spk5'].sum()), attn=at,
                 diag_best={kk: float(v) for kk, v in brow.items() if kk.startswith(('fr:', 'silent:'))},
                 q_norm_start=float(r0['q_norm']), q_norm_best=float(brow['q_norm']))
        if c == 'Kms':
            e['k_fire_best'], e['k_fire_start'] = float(brow[KLCOL]), float(r0[KLCOL])
            e['k_fire_test'] = float(next(r['rho'] for r in ne if r['module'] == KLMOD))
        # the tested weights are checkpoint.pth (the first best speaker-9 validation epoch); best+model.pt = the last epoch
        w = torch.load(ck, map_location='cpu')
        check_sd(w, c, where, 'checkpoint.pth')
        check_sd(torch.load(bm, map_location='cpu'), c, where, 'best+model.pt')
        kt = w['data_block.0.ssa.k_lif.neuron.tau']
        e['k_lif_tau'] = float(kt.reshape(-1)[0]) if kt.numel() else None
        hs = run_hashes(rd, where)                            # the run's own record = the files now (Codex BQ P1-4)
        for rel, h in (('model_state/checkpoint.pth', sha256(ck)), ('model_state/best+model.pt', sha256(bm)),
                       ('model_state/config.pt', sha256(cp))):
            if hs[rel] != h:
                stop(f'{where}: {rel} differs from the run hash record')
        ext[(c, s)] = e
        man[f'{c} seed {s}'] = dict(dir=d['dir'], checkpoint_sha256=sha256(ck), best_model_sha256=sha256(bm), config_sha256=sha256(cp),
                                    test_probs_sha256=sha256(tpp), diag_sha256=sha256(dpath),
                                    run_hashes_sha256=sha256(os.path.join(lg, 'run_hashes.sha256')), run_hashes=hs)
    return ext, man


def weights_check(path, man, gate_dir, log_root):
    """the weight list the driver wrote right after stage 2 ("<sha256>  <path>" relative to this folder): every listed file exists with
    its listed sha256; the list = every .pt / .pth and log/run_hashes.sha256 below the gate suite and the main suite (NWEIGHTS files);
    the 3 weight files and the hash record of every judged run are listed with the hash the judge read; the gate run has its 4"""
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
    if len(L) != NWEIGHTS:
        stop(f'weight list: {len(L)} files (want {NWEIGHTS})')
    roots = [os.path.realpath(log_root), os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(log_root)), GS))]
    found = set()
    for r in roots:
        for dp, _, fs in os.walk(r):
            found |= {os.path.join(dp, f) for f in fs if f.endswith(('.pt', '.pth')) or f == 'run_hashes.sha256'}
    if found != set(L):
        stop(f'weight list != the .pt / .pth files of the two suites: only listed {sorted(set(L) - found)[:2]}, only on disk '
             f'{sorted(found - set(L))[:2]}')
    bad = [p for p, h in sorted(L.items()) if sha256(p) != h]
    if bad:
        stop(f'weight files changed since the list was written: {bad[:3]}')
    for k, v in man.items():
        for f_, hk in (('model_state/checkpoint.pth', 'checkpoint_sha256'), ('model_state/best+model.pt', 'best_model_sha256'),
                       ('model_state/config.pt', 'config_sha256'), ('log/run_hashes.sha256', 'run_hashes_sha256')):
            p = os.path.realpath(os.path.join(v['dir'], f_))
            if L.get(p) != v[hk]:
                stop(f'{k}: {f_} not in the weight list with the hash the judge read')
    g = os.path.realpath(gate_dir)
    gl = {os.path.relpath(p, g) for p in L if p.startswith(g + os.sep)}
    if gl != {'model_state/config.pt', 'model_state/checkpoint.pth', 'model_state/best+model.pt', 'log/run_hashes.sha256'}:
        stop(f'weight list: the gate run files {sorted(gl)} (want its 3 weight files and its run_hashes.sha256)')
    return dict(files=len(L), sha256=sha256(path))


# ---------------------------------------------------------------------------------------------------------------- statistics
def rule(d):
    m = sum(d, Fraction(0)) / len(d) if isinstance(d[0], Fraction) else st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= Fraction(1, 2) and pos >= NEED) else 'worse' if (m <= -Fraction(1, 2) and neg >= NEED) else 'no clear difference'
    return m, pos, neg, v


def _bar(ok_acc, ex, corners, name, what):
    """ex and corners are exact Fractions (Codex BQ P3-1)"""
    lim = Fraction(3, 2)
    b = 'pass' if (ok_acc and ex <= lim) else 'below'
    if ok_acc and any((r <= lim) != (ex <= lim) for r in corners):
        b = 'withheld'
        FLAGS.append(f'{name}: {what} within the energy rounding (ratio {float(ex):.6f})')
    return b


def _gaps(R, a, c):
    """per-seed exact accuracy gaps a - c (%p), the rule, and the exact mean syn energy ratio with its two rounding corners (every
    energy moved by half its last printed digit; Fractions, Codex BQ P3-1)"""
    d = [Fraction(100 * (R[(a, s)]['_k'] - R[(c, s)]['_k']), 2264) for s in SEEDS]
    m, pos, neg, v = rule(d)
    ea = [Fraction(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    ec = [Fraction(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ha = [half(R[(a, s)]['syn_energy_uJ']) for s in SEEDS]
    hc = [half(R[(c, s)]['syn_energy_uJ']) for s in SEEDS]
    ex = sum(ea) / sum(ec)
    up = [sum(x + sg * y for x, y in zip(ea, ha)) / sum(x - sg * y for x, y in zip(ec, hc)) for sg in (1, -1)]
    return d, m, pos, neg, v, ex, up


def cmp_acc(R, a, c):
    """a - c on the exact test accuracy (%p); bar A on mean(E_a) / mean(E_c), bar B on the inverse, at the ratio and both corners"""
    d, m, pos, neg, v, ex, up = _gaps(R, a, c)
    name = f'{a} - {c}'
    bar = _bar(m >= Fraction(1, 10), ex, up, name, 'bar A')
    bar_rev = _bar(-m >= Fraction(1, 10), 1 / ex, [1 / r for r in up], name, 'bar B')
    return dict(name=name, d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m), mean_exact=str(m), pos=pos,
                neg=neg, accuracy_verdict=v, energy_x=float(ex), energy_x_exact=str(ex), energy_x_corners=[float(r) for r in up],
                _ex=ex, _up=up, bar=bar, bar_rev=bar_rev)


def cmp_report(R, a, c, key):
    """report-only gap on a 6-decimal field (per-seed gaps, mean and sign counts only; no verdict)"""
    d = [100 * (float(R[(a, s)][key]) - float(R[(c, s)][key])) for s in SEEDS]
    return dict(name=f'{a} - {c} [{key}]', d=d, mean_d=st.mean(d), pos=sum(x > 0 for x in d), neg=sum(x < 0 for x in d))


def report_acc(R, a, c):
    """report-only accuracy gap: per-seed gaps, mean, sign counts and the mean energy ratio; no verdict, bar or reading, and no flag
    (computed without the bars; Codex BQ P3-2)"""
    d, m, pos, neg, _, ex, _ = _gaps(R, a, c)
    return dict(name=f'{a} - {c}', d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m), mean_exact=str(m), pos=pos,
                neg=neg, energy_x=float(ex))


def reading(c):
    """shown / reversed from the accuracy verdict alone; for no clear difference the adoption bars: bar only, reverse bar only, not
    shown, or 'bar withheld' (a bar within the energy rounding; the accuracy verdict stands)"""
    v = c['accuracy_verdict']
    if v == 'better':
        return 'shown'
    if v == 'worse':
        return 'reversed'
    if 'withheld' in (c['bar'], c['bar_rev']):
        return 'bar withheld'
    return 'bar only' if c['bar'] == 'pass' else 'reverse bar only' if c['bar_rev'] == 'pass' else 'not shown'


def k_activity(ext):
    """K_ms key activity (a low-activity warning): the key-LIF firing of the tested (best-epoch) weights on the first 256 validation
    samples (diag.csv, 6 significant digits) >= KACT in every seed -> 'pass'; else 'low activity' (not a proof of silence). It limits
    the H2 / H3 labels only; their numbers and H1 are unchanged"""
    per = {s: ext[('Kms', s)]['k_fire_best'] for s in SEEDS}
    return dict(result='pass' if all(v >= KACT for v in per.values()) else 'low activity', per_seed=per, threshold=KACT,
                start={s: ext[('Kms', s)]['k_fire_start'] for s in SEEDS},
                test_firing={s: ext[('Kms', s)]['k_fire_test'] for s in SEEDS})


def _label(c, shown, reversed_, none, tail=''):
    v = reading(c)
    lab = shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else
        ' (an adoption bar lies within the energy rounding: bar reading withheld; the accuracy verdict stands)' if v == 'bar withheld'
        else '')
    return lab + tail


def cost_label(h1, mac_ok=True):
    """contribution-1 cost label on H1 = F - Km: accuracy part = the H1 verdict is not 'worse'; cost part = F / Km syops energy < 1 at
    the ratio and at both rounding corners (cheaper, exact), >= 1 at all three (not cheaper), else within the rounding (withheld).
    mac_ok False (a new row's MAC count is not the registered one, Codex BQ P2-4): the cost part is withheld. The text always gives the
    mean gap, the seed signs and the reading (a passed reverse bar B is named; Codex BQ P2-2)"""
    v, ex, cor = h1['accuracy_verdict'], h1['_ex'], h1['_up']
    acc = 'no clear accuracy loss' if v != 'worse' else 'K_m clearly more accurate'
    vals = [ex] + list(cor)
    cost = 'F cheaper' if all(r < 1 for r in vals) else 'F not cheaper' if all(r >= 1 for r in vals) else 'within the energy rounding'
    if not mac_ok:
        cost = 'MAC count differs from the registered one'
        FLAGS.append('H1 cost label: a K_m / K_ms MAC count differs from the registered 47.0886 M (cost part withheld)')
    elif cost == 'within the energy rounding':
        FLAGS.append(f'H1 cost label: F / K_m energy {float(ex):.6f} within the energy rounding')
    rd_ = reading(h1)
    gap = (f"H1 F - K_m {h1['mean_d']:+.3f} %p (F higher in {h1['pos']}, lower in {h1['neg']} of 5 seeds), verdict {v}, reading {rd_}"
           + ('; K_m passed the reverse adoption bar B (K_m mean accuracy >= 0.1 %p higher at <= 1.5x energy)' if h1['bar_rev'] == 'pass'
              else ''))
    tail = (f" [{gap}; syops synaptic energy F / K_m x{float(ex):.4f} (corners {float(cor[0]):.4f} / {float(cor[1]):.4f}); attention "
            "products are not in syops (report only)]")
    if v != 'worse' and cost == 'F cheaper':
        res = 'supported'
        text = (f'{SETTING}: F (keys from the hippocampus spikes) is cheaper than K_m (graded keys from the same Neocortex membrane the query '
                f'reads) in estimated synaptic energy without a clear accuracy loss ({gap}; not an equivalence, non-inferiority or '
                'significance claim; one design comparison on one task, a single fixed test set)')
    elif v == 'worse':
        res = 'not supported (accuracy)'
        text = (f'{SETTING}: not supported (accuracy): K_m (graded keys from the Neocortex membrane) is clearly more accurate than F; '
                f'cost part: {cost}')
    elif cost == 'F not cheaper':
        res = 'not supported (cost)'
        text = f'{SETTING}: not supported (cost): F is not cheaper than K_m in estimated synaptic energy; accuracy part: {acc}'
    elif not mac_ok:
        res = 'withheld (MAC count)'
        text = (f'{SETTING}: withheld (MAC count): a K_m / K_ms run has a MAC count other than the registered 47.0886 M; the cause is '
                f'looked at before any cost reading; accuracy part: {acc}')
    else:
        res = 'withheld (cost)'
        text = (f'{SETTING}: withheld (cost): the F / K_m synaptic energy ratio crosses 1 within the energy rounding; accuracy part: '
                f'{acc}')
    return dict(result=res, accuracy_part=acc, cost_part=cost, text=text + tail)


def key_label(h2, act):
    """H2 = the effect of adding the key LIF to the same membrane key current (integration, threshold, reset, surrogate gradient;
    Codex BQ P2-1), not a pure quantization effect"""
    fire = ' / '.join(f"{100 * act['per_seed'][s]:.4g}" if act['per_seed'][s] is not None else 'n/a' for s in SEEDS)
    tail = (f"; same parameter count and initial values, trained separately; K_ms key firing at the tested epoch {fire} % "
            f"(activity {act['result']}) [K_m - K_ms {h2['mean_d']:+.3f} %p, energy x{h2['energy_x']:.4f}, H2 reading {reading(h2)}]")
    if act['result'] != 'pass':
        return (f'H2 label withheld: low K_ms key activity (tested-epoch firing < {100 * KACT:.1f} % in a seed; a low-activity warning, '
                'not a proof of silence); the H2 numbers stand' + tail)
    return _label(h2,
                  f'{SETTING}: the graded membrane key (K_m) is clearly better than the same key current passed through the key LIF (K_ms)',
                  f'{SETTING}: passing the membrane key current through the key LIF (K_ms) is clearly better than the graded key (K_m)',
                  f'{SETTING}: no clear difference between the graded membrane key (K_m) and the same key current through the key LIF (K_ms) '
                  '(not an equivalence)', tail)


def ref_label(h3, act):
    """H3 = spike keys kept, key input path changed (hippocampus spikes at every step vs one membrane current copied to the steps,
    with its BN statistics; Codex BQ P2-1); per seed H3 = H1 + H2 (not a third independent result)"""
    tail = (f" [F - K_ms {h3['mean_d']:+.3f} %p, energy x{h3['energy_x']:.4f}, H3 reading {reading(h3)}; per seed H3 = H1 + H2, not an "
            "independent result]")
    if act['result'] != 'pass':
        return 'H3 label withheld: low K_ms key activity (see the H2 label); the H3 numbers stand' + tail
    return _label(h3,
                  f'{SETTING}: F (spike keys from the hippocampus) is clearly better than K_ms (spike keys from the Neocortex membrane current)',
                  f'{SETTING}: K_ms (spike keys from the Neocortex membrane current) is clearly better than F (spike keys from the hippocampus)',
                  f'{SETTING}: no clear difference between F and K_ms (spike keys from two input paths; not an equivalence)', tail)


def fmt(c):
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f" | {c['energy_x']:.4f}x | {c['bar']} | {c['bar_rev']} | {reading(c)}" if 'energy_x' in c else ' | | | |'
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['accuracy_verdict']}{e} |"


def fmt_rep(c):
    """a report-only row: per-seed gaps, mean, sign counts, energy ratio (no verdict)"""
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f"{c['energy_x']:.4f}x" if 'energy_x' in c else ''
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {e} |"


REG = (('H1', 'F', 'Km'), ('H2', 'Km', 'Kms'), ('H3', 'F', 'Kms'))
REP = tuple((x, y) for x in NEWC for y in ('Q0', 'Q1', 'Q2', 'L', 'D', 'S'))


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='')
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--npz', default='')
    ap.add_argument('--log_root', default='')
    ap.add_argument('--stored', default=STORED_RAW)
    ap.add_argument('--stored31', default=STORED31_RAW)
    ap.add_argument('--stored_dec', default=STORED_DEC)
    ap.add_argument('--weights', default='', help='the weight list the driver wrote right after stage 2')
    ap.add_argument('--rows-only', dest='rows_only', action='store_true')
    ap.add_argument('--no-code-check', dest='no_code', action='store_true', help=f'skip the git comparison with {BASE_SHA} (tests only)')
    ap.add_argument('--gate', action='store_true')
    ap.add_argument('--gate_raw', default='', help='the stage-1 gate raw.txt: a registered reading re-checks the gate')
    ap.add_argument('--gate_log_root', default='', help='--gate: the gate suite log folder (also check the gate run folder)')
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
    if not a.rows_only and not (a.npz and a.log_root and a.gate_raw and a.weights):
        stop('a registered reading needs --npz, --log_root, --gate_raw and --weights (--rows-only is for the judge tests only)')
    code = False
    if not a.no_code:
        code = registered_code(a.sha)
    g = None
    if not a.rows_only:
        with contextlib.redirect_stdout(io.StringIO()):
            g = gate(a.gate_raw, a.ref, a.sha, os.path.join(os.path.dirname(os.path.realpath(a.log_root)), GS))
    S = load_stored(a.stored, a.stored31)
    fa = stored_attn(a.stored_dec)
    N = parse(a.raw, NEWC, a.sha, os.path.basename(a.raw))
    R = {**S, **N}
    ext, man, wl = {}, {}, None
    if not a.rows_only:
        yte, sub = load_test(a.npz)
        ext, man = artifacts(N, yte, sub, a.log_root)
        if len(man) != len(NEWC) * len(SEEDS):
            stop(f'{len(man)} run folders checked (want {len(NEWC) * len(SEEDS)})')
        gd = g['dir']
        if os.path.realpath(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(gd))))) != \
                os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(a.log_root)), GS)):
            stop(f'gate run folder {gd} is not in the gate suite {GS} beside --log_root')
        wl = weights_check(a.weights, man, gd, a.log_root)
    C = {}
    for gk, x, y in REG:
        C[gk] = cmp_acc(R, x, y)
        C[gk]['reading'] = reading(C[gk])
    P = {f'{x} - {y}': report_acc(R, x, y) for x, y in REP}
    rep = [cmp_report(R, x, y, k) for _, x, y in REG for k in ('acc_unseen45', 'macro_f1')]
    act = k_activity(ext) if ext else dict(result='not checked (rows only)', per_seed={s: None for s in SEEDS}, threshold=KACT)
    macs = {f'{c} seed {s}': N[(c, s)]['MAC_op_M'] for c in NEWC for s in SEEDS}
    mac_ok = all(v == MAC_REG[k.split()[0]] for k, v in macs.items())
    cl = cost_label(C['H1'], mac_ok)
    registered = (not a.rows_only) and code is True
    if registered:
        labels = dict(cost_label=cl['text'], key_label=key_label(C['H2'], act), reference_label=ref_label(C['H3'], act))
    else:                                    # Codex BQ P1-3: no label outside a registered reading (the numbers and verdicts only)
        cl = dict(result='none (not a registered reading)', accuracy_part=None, cost_part=None, text='not a registered reading: no label')
        labels = dict(cost_label=cl['text'], key_label=cl['text'], reference_label=cl['text'])
    fmac = st.mean(float(R[('F', s)]['MAC_op_M']) for s in SEEDS)
    kmac = st.mean(float(N[('Km', s)]['MAC_op_M']) for s in SEEDS)
    fsyn = st.mean(float(R[('F', s)]['syn_energy_uJ']) for s in SEEDS)
    cl = dict(cl, mac_counts=macs, mac_registered=dict(MAC_REG), mac_ok=mac_ok,
              structure=dict(km_mac_only_uJ=kmac * E_MAC, f_mean_syn_uJ=fsyn, f_mean_mac_M=fmac, km_mean_mac_M=kmac,
                             note='K_m energy from its MAC count alone (4.6 pJ x MAC) vs the stored F mean synaptic energy: when the '
                                  'first is larger, the cost part is fixed by the structure (the MAC classification) before any AC'))
    C = {gk: {k: v for k, v in c.items() if not k.startswith('_')} for gk, c in C.items()}
    out = dict(registered_reading=registered, sha=a.sha, task='SHD',
               registration=dict(registered=registered, gate_passed=g is not None, gate=g, rows=len(N), artifacts=len(man),
                                 raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA, stored31_raw_sha256=STORED31_RAW_SHA,
                                 stored_decision_sha256=STORED_DEC_SHA, npz_sha256=NPZ_SHA if man else None, weights=wl,
                                 code_checked=(f'--sha {a.sha} = tag {TAG} = HEAD, tracked code clean, code = {BASE_SHA} apart from '
                                               'the registered change' if code
                                               else 'no (--no-code-check: tests only, not a registered reading)'), tag=TAG,
                                 official='only with the driver line "ALL DONE" (judge rc 0 and the weight list re-checked after it)'),
               comparisons=C, readings={gk: C[gk]['reading'] for gk in C}, verdicts={gk: C[gk]['accuracy_verdict'] for gk in C},
               cost=cl, report_only=P, report_only_subsets=rep, kms_activity=act, labels=labels, flags=list(FLAGS))
    cells = {}
    for c in ('F',) + NEWC + Q31C + ('L', 'D', 'S'):
        gm = lambda k: st.mean(100 * float(R[(c, s)][k]) for s in SEEDS)
        v = dict(acc=gm('acc'), acc_per_seed=[100 * float(R[(c, s)]['acc']) for s in SEEDS], acc_unseen45=gm('acc_unseen45'),
                 acc_seen_train=gm('acc_seen_train'), macro_f1=gm('macro_f1'),
                 syn_energy_uJ=st.mean(float(R[(c, s)]['syn_energy_uJ']) for s in SEEDS),
                 total_fft_uJ=st.mean(float(R[(c, s)]['total_fft_uJ']) for s in SEEDS),
                 MAC_op_M=st.mean(float(R[(c, s)]['MAC_op_M']) for s in SEEDS), AC_op_M=st.mean(float(R[(c, s)]['AC_op_M']) for s in SEEDS),
                 rho_neo=None if c == 'D' else st.mean(float(R[(c, s)]['rho_neo']) for s in SEEDS),
                 rho_hippo=st.mean(float(R[(c, s)]['rho_hippo']) for s in SEEDS),
                 best_epoch=[int(R[(c, s)]['best_epoch']) for s in SEEDS], params=PARAMS[c])
        if c == 'F':
            v['attn_uJ_aux'] = fa
        if ext and c in NEWC:
            v.update(acc_spk4=st.mean(100 * ext[(c, s)]['spk4'] for s in SEEDS), acc_spk5=st.mean(100 * ext[(c, s)]['spk5'] for s in SEEDS),
                     attn_uJ_aux=st.mean(ext[(c, s)]['attn']['attn_uJ'] for s in SEEDS),
                     attn_uJ_once_aux=(None if c != 'Km' else st.mean(ext[(c, s)]['attn']['attn_uJ_once'] for s in SEEDS)),
                     attn_per_seed={s: ext[(c, s)]['attn'] for s in SEEDS}, q_norm_best=[ext[(c, s)]['q_norm_best'] for s in SEEDS],
                     k_lif_tau=[ext[(c, s)]['k_lif_tau'] for s in SEEDS])
        cells[c] = v
    out['cells'] = cells
    if ext:                                                  # report only: syops + attention (as run / once) relative to F
        fs = cells['F']['syn_energy_uJ'] + fa
        out['attention_inclusive_ratio'] = {c: dict(as_run=(cells[c]['syn_energy_uJ'] + cells[c]['attn_uJ_aux']) / fs,
                                                    once=(None if cells[c]['attn_uJ_once_aux'] is None else
                                                          (cells[c]['syn_energy_uJ'] + cells[c]['attn_uJ_once_aux']) / fs)) for c in NEWC}
    mf = dict(sha=a.sha, npz_sha256=NPZ_SHA, raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA,
              stored31_raw_sha256=STORED31_RAW_SHA, weights=wl, runs=man) if man else None
    L = ['# qa32 SHD judge (keys from the Neocortex membrane: K_m graded / K_ms spikes vs F)', '',
         ('**NOT a registered reading** (' + ('rows only' if a.rows_only else 'no code check') + ')' if not registered else
          f'sha {a.sha} ({TAG}); code = {BASE_SHA} + the registered change; gate re-checked ({g["rows"]} row, {g["fields"]} fields); '
          f'artifacts verified ({len(man)} new runs, manifest.json); weight list {wl["files"]} files re-hashed; stored qa30 rows sha256 '
          f'{STORED_RAW_SHA[:12]}, qa31 rows {STORED31_RAW_SHA[:12]}; key = official test accuracy (%p); tested weights = checkpoint.pth '
          '(the first best speaker-9 validation epoch)'), '',
         '| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |',
         '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {gk} " + fmt(c)[1:] for gk, c in C.items()]
    L += ['', '## registered labels' if registered else '## labels (none: not a registered reading)', '',
          f"- contribution-1 cost label: **{cl['result']}** — {labels['cost_label']}",
          f"- key label (H2, adding the key LIF to the same membrane key current): {labels['key_label']}",
          f"- reference label (H3, spike keys from two input paths; per seed H3 = H1 + H2): {labels['reference_label']}", '',
          f"MAC counts of the new rows: {'all ' + MAC_REG['Km'] + ' M (registered)' if mac_ok else macs}; K_m MAC-only energy "
          f"{kmac * E_MAC:.4f} uJ vs stored F mean synaptic energy {fsyn:.4f} uJ (structure of the cost part)", '',
          f"K_ms key activity (low-activity warning at {KACT}): {act['result']}"]
    if ext:
        L.append('K_ms key-LIF test firing (neuron_energy.csv, report only): ' + ' / '.join(
            f"{100 * act['test_firing'][s]:.4g}" for s in SEEDS) + ' %')
    L += ['', 'Report only (no verdict, bar or reading):', '', '| comparison | per seed (%p) | mean | + / - | energy A / B |',
          '|---|---|---|---|---|'] + [fmt_rep(c) for c in P.values()]
    L += ['', '## report only (subsets and macro-F1; no verdict)', '', '| comparison | per seed (%p) | mean | + / - | |', '|---|---|---|---|---|'] \
        + [fmt_rep(c) for c in rep]
    L += ['', '## cells (5-seed means)', '', '| cond | acc % per seed | acc % | speakers 4 / 5 | syn uJ | MAC M | AC M | total uJ | '
          'Neocortex firing | Hippocampus firing | params | best epochs |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c, v in cells.items():
        rn = '' if v['rho_neo'] is None else f"{v['rho_neo']:.4f}"
        L.append(f"| {c} | {' / '.join(f'{x:.2f}' for x in v['acc_per_seed'])} | {v['acc']:.2f} | {v['acc_unseen45']:.2f} | "
                 f"{v['syn_energy_uJ']:.2f} | {v['MAC_op_M']:.4f} | {v['AC_op_M']:.4f} | {v['total_fft_uJ']:.2f} | {rn} | "
                 f"{v['rho_hippo']:.4f} | {v['params'][0]} / {v['params'][1]} | {v['best_epoch']} |")
    if ext:
        air = out['attention_inclusive_ratio']
        L += ['', 'Attention products (report only; not in syops; estimates of the non-zero products over the T_h steps, not the dense GPU '
              'operation count): F (stored qa30 mean) ' + f'{fa:.4f} uJ (additions); '
              + f"Km {cells['Km']['attn_uJ_aux']:.4f} uJ as run / {cells['Km']['attn_uJ_once_aux']:.4f} uJ once per token pair (graded x "
              f"graded MACs at 4.6 pJ; q and k are the same at every step); Kms {cells['Kms']['attn_uJ_aux']:.4f} uJ (additions at 0.9 pJ; "
              'its key spikes differ between steps: no once value)',
              '(syops + attention) / F: ' + f"Km x{air['Km']['as_run']:.4f} as run, x{air['Km']['once']:.4f} once; "
              f"Kms x{air['Kms']['as_run']:.4f}"]
    L += ['', 'Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); K_m / K_ms add k_linear on the real-valued membrane once per token '
          '(MAC) and drop it on the hippocampus spikes (AC); q k^T and A v are not counted by syops.', '',
          'flags: ' + ('; '.join(FLAGS) if FLAGS else 'none')]
    out['flags'] = list(FLAGS)
    return out, mf, L


def main(argv=None):
    a = parse_args(argv)
    FLAGS.clear()
    if not re.fullmatch(r'[0-9a-f]{7,40}', a.sha):
        stop(f'--sha {a.sha}')
    if a.precheck:
        S = load_stored(a.stored, a.stored31)
        fa = stored_attn(a.stored_dec)
        h = sha256(a.ref)
        if h != REF_SHA:
            stop(f'gate reference {a.ref}: sha256 {h} (want {REF_SHA})')
        manifest()
        code = 'skipped (--no-code-check)' if a.no_code else registered_code(a.sha)
        print(f'PRECHECK PASS: stored rows {len(S)} (qa30 sha256 {STORED_RAW_SHA[:12]} / {STORED_SHA}, qa31 sha256 {STORED31_RAW_SHA[:12]} / '
              f'{STORED31_SHA}), stored F attention {fa} uJ, gate reference sha256 {REF_SHA[:12]}, config manifest '
              f'{len(manifest()["base"])} base keys (sha256 {MANIFEST_SHA[:12]}), code check {code}')
        return dict(stored=len(S))
    if a.gate:
        return gate(a.raw, a.ref, a.sha, a.gate_log_root or None)
    if not a.out:
        stop('--out is required')
    if os.path.exists(os.path.join(a.out, 'decision.json')):          # Codex BQ P1-3: never over an earlier reading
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
