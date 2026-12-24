"""MODI 2026-12-24 (qa35 / E37; to be pre-registered in docs/MODI_PROJECT_LOG.md). SHD judge of the dendrite proposal stage 2
(scripts/qa35_driver.sh, run_shd_qa30.sh, train_shd_qa30.py; user request 12-23 / 12-24 "(가) + query에 spike 넣지 않음 마지막 LIF layer의
4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)"). The protocol, row checks, artifact checks,
gate and registered-reading rules are those of summarize_qa32_shd.py (same trainer, same RESULT fields); this judge reads the two new
soma-free conditions and the stored qa30 / qa31 rows it compares with (MIT-BIH: summarize_qa35_mitbih.py; joint: summarize_qa35.py).

Protocol: SHD 10 ms x 1 s -> 100 tokens of 700 counts; training = official train without speaker 9 (7,329), validation = speaker 9
(827), checkpoint = best validation accuracy (earlier epoch on ties), the official test (2,264) once. Key = test accuracy (%p).
Seeds 42 / 7 / 2026 / 123 / 1024; no relative position bias (pe 0).
  F    pop LIF (na) memd query: q = BN(m), m = the last Neocortex layer's reset-before soma membrane         stored (qa30, 72a795f44)
  Q1   qa31: q = BN(Linear(4D, D)(the last layer's 4 non-resetting branch states)), soma kept at every site  stored (qa31, a35181d8b)
  Q0 / Q2 (qa31), L / D / S (qa30)                                                                     stored, report only
  S2   soma-free Neocortex (--neo_dend graded): every Neocortex site (embedding, 2 layers) = 4 self-firing LIF branches per unit
       (tau 4 / 8 / 16 / 32, threshold 1, arctan 5, subtractive reset, no soma); [N, B, 4, D] streams; the layer Linear (F's D x D) shared
       by the 4 branch streams, BatchNorm1d(4D) per branch, the membrane shortcut per branch; q = BN(Linear(4D, D)(the last site's 4
       branch pre-reset membranes)) once per token, copied to the T_h = 4 steps (graded); keys / values = hippocampus spikes; the
       sequential loop (no linear recurrence: firing branches are not linear)                                     new
  S2q  S2 + a query LIF over the T_h steps (--neo_dend lif)                                                       new
Registered comparisons (d_s = acc_A,s - acc_B,s in %p, exact count ratios): G1 S2 - Q1 (main; S2: self-firing, resetting branches,
no soma; Q1: non-resetting branches and the soma kept, the query reads only the last site's 4 branch states; the branch dynamics and
reset, the 4 spike streams, per-branch BN and the removal of the soma change together; the same: the parameter count and the query
projection form; Codex BX2-11), G2 S2 - F, G3 S2 - S2q (graded vs spike
query; positive = graded better). Report only (per-seed gaps, mean, sign counts, energy ratio; no verdict / bar / reading): S2 - Q0,
S2q - Q2, S2q - F, S2q - Q1, S2 - D, S2 - L, Q1 - F, the speaker-4/5 and macro-F1 gaps of G1 - G3, and the interaction
(S2 - S2q) - (Q1 - Q2) (Codex BX).
accuracy_verdict: better = mean >= +0.5 and >= 4 of 5 seeds positive; worse = mean <= -0.5 and >= 4 of 5 negative; else no clear
difference (exact, never on a rounding boundary). Bars (separate adoption indicators): bar A = mean >= +0.1 and mean syn energy A / B
<= 1.5; bar B (reverse) = mean <= -0.1 and B / A <= 1.5; a bar that flips with the energies moved by half their last printed digit is
'withheld'. Reading: shown (better), reversed (worse); for no clear difference: bar only, reverse bar only, bar withheld, not shown.
Activity check (registered, both too low and too high; = the MIT-BIH rule): the test firing (log/neuron_energy.csv rho, the tested
weights checkpoint.pth) of each soma-free site (encoding_neo.emb_lif, time_block.Mem.0.lif, time_block.Mem.1.lif; the 4 branches
pooled) in [0.001, 0.5] in every seed of S2 and S2q, and S2q's query LIF in [0.001, 0.5] in every seed -> 'pass'; otherwise 'fail' and
the labels using the failing condition are withheld (S2: G1 / G2 / G3; S2q: G3); the numbers stand. Report only: the per-branch firing
of the tested epoch (diag.csv frk0..frk3 columns, the first 256 validation samples) and its silent-unit fractions.
Structure (fail-closed): a new row's MAC count must be the registered 52.2342 M (= Q1's 52.0806 M + the per-branch layer BNs 2 x 100 x
3 x 128 x 2 = 0.1536 M; firing-independent; MAC_REG).
Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); the attention products are report only (graded or spike q x binary k =
additions; train_shd_qa30.attention_ops). Labels exist only in a registered reading (--sha = the tag commit = HEAD, tracked code clean,
code_same; full artifacts; Codex BQ P1-3); the official reading is the driver's run that ends with "ALL DONE".
Fail-closed (Stop, exit 2): as summarize_qa32_shd.py: the code at --sha = BASE_SHA apart from the registered training files (with the
reviewed contents TRAIN_BLOBS) and the registered non-training files; the qa30 row checks on every row (new and stored), the stored files
= their registered sha256 and sha, the new rows exactly S2 / S2q x 5 seeds with the registered sha, parameter counts, spiking-layer counts
and MAC count; (registered reading) the gate re-checked (--gate_raw), the artifacts of every new run (folder names, config.pt = the full
manifest qa35_shd_config_manifest.json + run-specific keys = the row / folder, checkpoint.pth and best+model.pt = the registered
state-dict signature (finite; the fixed key-LIF buffers; S2q's query-LIF buffers = them; the site tau buffers 4 / 8 / 16 / 32), the exact
headers of final+result.csv / best_log_0.csv / speaker_result.csv / attn_ops.csv / diag.csv / neuron_energy.csv, test_probs.npz
reproducing the counts, diag validation accuracy = the epoch log, firing and silent fractions in [0, 1], the attention counts consistent
with their energies and bounds), each run's own hash record (log/run_hashes.sha256) = its files, and the weight list (--weights).
Gate (--gate): the new rows are exactly {(F, 0, 42)} with epochs 1 and equal the committed qa30 smoke row in the 35 fields other than
time_s / sha / dir; with --gate_log_root also the gate run folder, config, weights, files and its hash record.
usage (classification folder):
  python summarize_qa35_shd.py --raw R --sha S --out O --npz N --log_root L --gate_raw G --weights W
  python summarize_qa35_shd.py --gate --raw G --ref results/flif-v1-shd-qa30-smoke/raw.txt --sha S [--gate_log_root log/flif-v1-shd-qa35-gate]
  python summarize_qa35_shd.py --precheck --sha S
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
NEWC = ('S2', 'S2q')
OLDC = ('F', 'M', 'S', 'P', 'L', 'D')                                 # the stored qa30 file (all parsed; F / L / D / S used)
Q31C = ('Q0', 'Q1', 'Q2')                                            # the stored qa31 SHD file (report only)
CONDS = OLDC + Q31C + NEWC
DEND = {'S2': 'graded', 'S2q': 'lif'}
NEED = 4
KEYS = ('exp dataset cond pe seed epochs epochs_run acc macro_f1 n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
        'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
        'acc_unseen45 macro_f1_unseen45 n_unseen45 acc_seen_train n_seen_train acc_val_spk n_val_spk best_epoch val_acc_best params '
        'params_used time_s sha dir').split()
FIXED = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', pe='0', epochs='50', epochs_run='50', n='2264', n_unseen45='1840',
             n_seen_train='381', n_val_spk='43')
NVAL = 827
SUBN = dict(unseen45=1840, seen_train=381, val_spk=43)
# registered parameter counts (created / used without the weak decoder): qa30's, qa31's, and S2 = S2q = Q1 (the soma mixing weights
# 3 x 4 D removed, the layer BNs + 2 x 2 x 3 D; measured from the built models, check_qa35_build.py b2, and the smoke rows)
PARAMS = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
          'D': (192256, 192256), 'Q0': (406528, 316928), 'Q1': (455680, 366080), 'Q2': (455680, 366080), 'S2': (455680, 366080),
          'S2q': (455680, 366080)}
# spiking layers counted by syops / the recorder (smoke rows): S2 10 (3 soma-free sites + 7 hippocampus LIF), S2q 11 (+ the query LIF)
NLAYERS = dict(F=10, M=10, S=10, P=10, L=10, D=8, Q0=10, Q1=10, Q2=11, S2=10, S2q=11)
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
ACT_LO, ACT_HI = 0.001, 0.5                                           # registered activity bounds (test firing, pooled branches)
# the MAC count syops gives S2 / S2q (smoke rows): Q1's 52.0806 (F 45.5270 + W_q on the graded membranes 512 x 128 x 100 = 6.5536 M) +
# the layer BNs on 4D instead of D (2 layers x 100 tokens x 3 x 128 x 2 = 0.1536 M) = 52.2342 M; firing-independent (a structural check)
MAC_REG = {'S2': '52.2342', 'S2q': '52.2342', 'F': '45.5270', 'Q1': '52.0806'}
PARENT = (r'(\d{6})\+{c}_pe0\+seed{s}\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
          r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+50\+lr\+0\.001\+gating\+attn')
BASE = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1' + x + '_nresms_nalif_psi0.5_nromemd_ts1_f0_wdx'
        for c, x in dict(S2='_ndg', S2q='_ndl').items()}                # no _nlr: S2 / S2q run without the linear recurrence
CFG_COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0,
                  alpha=0.0, tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4,
                  wd_exclude_1d=1, epoch=50, hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False,
                  model='myModel', ssa_pe=0, num_classes=20, num_channels=700, seq_len=100, time_num_layers=2,
                  neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0)
CFG_NEO = dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
               neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
CFG = {c: dict(CFG_NEO, neo_linrec=0, neo_dend=k) for c, k in DEND.items()}
CFG_DEFAULT = dict(neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform='none', neo_key_mem='none', attn_causal=0)   # attn_causal: qa33 (base)
FLAGS = []
MANIFEST = os.path.join(HERE, 'qa35_shd_config_manifest.json')
RUNSPEC = ('save_result_path', 'save_log_path', 'save_model_state_path', 'date', 'model_params', 'model_params_used', 'best_epoch',
           'best_val_acc')
KLCOL = 'fr:data_block.0.ssa.k_lif.neuron'
# diag.csv header of the F gate run (qa30 / qa32) and of S2 / S2q (1-epoch smoke runs at the registering code: the soma-free sites have no
# '.neuron' suffix, per-branch columns frk0..frk3; S2q adds the query LIF)
DIAG_HEAD_F = ['epoch', 'fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron',
               'fr:time_block.Mem.1.lif.neuron', KLCOL, 'fr:data_block.0.ssa.v_lif.neuron',
               'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
               'fr:data_block.0.mlp.fc2.lif.neuron', 'silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron',
               'silent:time_block.Mem.1.lif.neuron', 'q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
SITES = ('encoding_neo.emb_lif', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif')
QLMOD = 'data_block.0.ssa.q_lif.neuron'
# Codex BX-05: (T, neurons_per_sample) of every S2 / S2q neuron_energy.csv row by its path (the smoke files: the 3 soma-free sites 'neo',
# 100 bins x 4 branches x 128; every other module 'hippo', T_h 4 x 100 x 128); kind 'lif' everywhere
NE_SHAPE = {'neo': ('100', 512.0), 'hippo': ('4', 12800.0)}
QLCOL = 'fr:' + QLMOD
DIAG_HEAD_S2 = (['epoch', 'fr:encoding.emb_lif.neuron'] + [f'fr:{m}' for m in SITES] + [KLCOL, 'fr:data_block.0.ssa.v_lif.neuron', QLCOL,
                'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
                'fr:data_block.0.mlp.fc2.lif.neuron'] + [f'silent:{m}' for m in SITES] + [f'frk{k}:{m}' for m in SITES for k in range(4)]
               + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc'])
FR_HEAD = (['weights', 'score', 'acc', 'macro_f1'] + [f'f1_{i}' for i in range(20)]
           + ['n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
              'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers',
              'kappa'])
FR_SAME = ('acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
           'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers')
BL_HEAD = ['epoch', 'train_loss', 'train_ce', 'val_acc', 'val_macro_f1']
SPK_HEAD = (['acc_all', 'macro_f1_all', 'n_all', 'acc_unseen45', 'macro_f1_unseen45', 'n_unseen45', 'acc_seen_train', 'macro_f1_seen_train',
             'n_seen_train', 'acc_val_spk', 'macro_f1_val_spk', 'n_val_spk'] + [f'acc_spk{k}' for k in range(12)])
# attention counts (train_shd_qa30.attention_ops): binary keys (hippocampus spikes) in every judged condition -> F's header
AO_HEAD = {c: ['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'] for c in ('F', 'S2', 'S2q')}
NNZ = 4 * 100 * 128                                                   # T_h x N x C key / value entries per sample (x rho = non-zero ones)
QK_MAX = 4 * 8 * 100 * 100 * 16                                      # T_h x heads x N x N x head dim per sample (5,120,000)
TH = 4
NE_HEAD = ['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J']
KLMOD = 'data_block.0.ssa.k_lif.neuron'
NE_MODS_F = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', KLMOD, 'data_block.0.ssa.v_lif.neuron',
             'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
             'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron']
NE_MODS_S2 = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif', QLMOD, KLMOD, 'data_block.0.ssa.v_lif.neuron',
              'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
              'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif']   # the smoke files (S2q; S2 lacks QLMOD)
# sha256 of the sorted "key:shape:dtype" lines of the state dict (checkpoint.pth and best+model.pt): F = the qa30 / qa32 signature; S2 /
# S2q = the 1-epoch smoke runs at the registering code
KEYSIG = {'F': '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b',
          'S2': '7acb12f41c2126ce12f40d1928ff2a58914f22a846a0aad2e2a0c20123a55889',
          'S2q': 'c9f34ded28b6054ce823d66e93477cd4416fb5c5827fb6470c263eab7c397f90'}
KLIF_KEYS = ['data_block.0.ssa.k_lif.neuron.b', 'data_block.0.ssa.k_lif.neuron.tau']
KLIF_VAL = {'data_block.0.ssa.k_lif.neuron.b': [1.0] * 4, 'data_block.0.ssa.k_lif.neuron.tau': [2.0]}   # fixed buffers (Codex BQ P1-4)
QLIF_VAL = {'data_block.0.ssa.q_lif.neuron.b': [1.0] * 4, 'data_block.0.ssa.q_lif.neuron.tau': [2.0]}   # S2q: a copy of the key LIF
QLIN = (128, 512)
# the run's own hash record (train_shd_qa30.write_run_hashes; independent copy of its file list and order; Codex BQ P1-4)
RUN_HASH_FILES = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
                  'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv',
                  'log/attn_ops.csv', 'log/neuron_energy.csv')
# the gate run (F seed 42, 1 epoch; the F folder names of the qa30 smoke run)
GATE_PARENT = (r'(\d{6})\+F_pe0\+seed42\+model\+myModel\+keep_ratio\+0\.0\+patch_size\+1\+time_num_layers\+2\+embed_dim\+128\+num_heads\+8'
               r'\+alpha\+0\.0\+mlp_ratios\+1\.0\+epoch\+1\+lr\+0\.001\+gating\+attn')
GATE_BASE = 'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
MANIFEST_SHA = '350b8a335e80d2d8140c7df97de3cdca990ab4c79577fdf3e5dd4e2c1c130b3f'   # the reviewed manifest (renewed at registration)
SETTING = 'SHD, 100 tokens, relative position bias off'
# ------------------------------------------------------------------------------------------------- code at the registering commit
BASE_SHA = 'f543121da'            # the branch tip the registration commit sits on: the qa33 pre-registration (tag
#                                   exp/nsmt-flif-neo-20261224-qa33-prereg; parent cbaf3f207 = qa34 results); work started on e6169f471
TAG = 'exp/nsmt-flif-neo-20261224-qa35-prereg'
GS, MS = 'flif-v1-shd-qa35-gate', 'flif-v1-shd-qa35'
NWEIGHTS = 44                                                        # (1 gate + 10 main runs) x (config.pt, checkpoint.pth, best+model.pt,
#                                                                      log/run_hashes.sha256)
REG_OUT = os.path.join(HERE, 'results', MS)                          # the registered output folder (registered readings only)
TRAIN_CHANGED = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'neurons.py', 'layers.py', 'model.py', 'config.py', 'load_model.py', 'train_shd_qa30.py', 'scripts/run_mitbih4.sh',
    'scripts/run_shd_qa30.sh')}
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'summarize_qa35_mitbih.py', 'test_summarize_qa35_mitbih.py', 'summarize_qa35_shd.py', 'test_summarize_qa35_shd.py', 'summarize_qa35.py',
    'test_summarize_qa35.py', 'check_qa35_build.py', 'make_qa35_manifest.py', 'qa35_config_manifest.json', 'qa35_shd_config_manifest.json',
    'qa35_efficiency.py', 'test_qa35_efficiency.py', 'scripts/qa35_driver.sh', 'scripts/check_qa35_cmd.sh', 'scripts/test_qa35_pool.sh',
    'qa35_predictions.md')}   # Codex BX-17 / BX-18: the pool mock test; the registered predictions (written before any smoke output, + addendum)
# the qa33 registration files (non-training; in the base commit f543121da, listed so that the code check also accepts them if they change
# before this registration, e.g. a judge fix; results/flif-v1-qa33-prereg/* are text files under results/, accepted by the results rule)
NONTRAIN |= {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'qa33_reg.py', 'summarize_qa33.py', 'summarize_qa33_mitbih.py', 'summarize_qa33_shd.py', 'test_summarize_qa33.py',
    'test_summarize_qa33_mitbih.py', 'test_summarize_qa33_shd.py', 'reeval_qa33_mitbih.py', 'make_qa33_manifest.py',
    'qa33_mitbih_config_manifest.json', 'qa33_shd_config_manifest.json', 'scripts/qa33_driver.sh', 'scripts/check_qa33_cmd.sh',
    'check_qa33_build.py')}
REG_DOCS = {'docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md'}
# git blob ids of the TRAIN_CHANGED files as reviewed (written by `git hash-object` on the qa35 worktree before the registration
# commit); None = not yet filled (blob_problems fails closed)
TRAIN_BLOBS = {
    'NSMT/nsmt_flif_v1/classification/config.py': '683981e2ac9d8f249b5cc7969cfa0cb77abd75df',
    'NSMT/nsmt_flif_v1/classification/layers.py': '4bb33313dab8ea37e7f2b81b610a7ece13e14107',
    'NSMT/nsmt_flif_v1/classification/load_model.py': 'ef7291503d38826a1c2144ad0c967d22d4a0877a',
    'NSMT/nsmt_flif_v1/classification/model.py': 'd45f35cc2d003259d42302c9619667e0705c8df0',
    'NSMT/nsmt_flif_v1/classification/neurons.py': 'f5890e5d4215dea17db8ef6e3a934aff651523df',
    'NSMT/nsmt_flif_v1/classification/scripts/run_mitbih4.sh': 'a5b0345ae03e0ca6519471034b3433aeef6f33ed',
    'NSMT/nsmt_flif_v1/classification/scripts/run_shd_qa30.sh': 'd2bb8f88b025384662935f130f01db545ef37fc2',
    'NSMT/nsmt_flif_v1/classification/train_shd_qa30.py': '5659d43bc5df66854cdd05229e22018a53d1506a',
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


def _hex40(v):
    return isinstance(v, str) and len(v) == 40 and all(c in '0123456789abcdef' for c in v)


def blob_problems(blob_of):
    """TRAIN_CHANGED files whose content (git blob id, from blob_of(path)) is not the reviewed one in TRAIN_BLOBS; Codex BX-09: every
    registered value must be a 40-hex blob id and every lookup must succeed with one (a None registered value or a failed lookup is a
    problem, never a match)"""
    if set(TRAIN_BLOBS) != TRAIN_CHANGED:
        return [f'TRAIN_BLOBS keys != TRAIN_CHANGED: {sorted(set(TRAIN_BLOBS) ^ TRAIN_CHANGED)[:4]}']
    bad = [f'{f}: registered {TRAIN_BLOBS[f]!r} is not a 40-hex blob id' for f in sorted(TRAIN_CHANGED) if not _hex40(TRAIN_BLOBS[f])]
    for f in sorted(TRAIN_CHANGED):
        g = blob_of(f)
        if not _hex40(g):
            bad.append(f'{f}: blob lookup gave {g!r}')
        elif g != TRAIN_BLOBS[f]:
            bad.append(f)
    return bad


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
def gate(raw, ref, sha, glr=None, test=None):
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
    ga = gate_artifacts(G[('F', '0', '42')], glr, test) if glr else None
    print(f'gate PASS: {len(G)} rows {sorted(G)}, {len(fields)} fields each equal to the committed smoke rows (reference sha256 '
          f'{REF_SHA[:12]}, run sha {sha})' + (f'; gate run folder, config, files and weights checked ({ga["files"]} hashed files)'
                                               if ga else '; gate run folder not checked (no --gate_log_root)'))
    return dict(rows=len(G), fields=len(fields), dir=G[('F', '0', '42')]['dir'], artifacts=ga)


def gate_artifacts(d, glr, test=None):
    """the gate run (F seed 42, 1 epoch): log_root/SHD/<date>/<F parent, epoch 1>/<F base>; config.pt = the manifest with epoch 1, cond F,
    neo_dend 'none', neo_linrec 1 (F as trained in qa30) and the hand subset; checkpoint.pth / best+model.pt = F's model (signature, finite, fixed key-LIF buffers);
    final+result.csv = the row; best_log_0.csv one epoch; best_epoch.txt, config date / best_val_acc = the row; test_probs.npz and
    speaker_result.csv reproduce the row (probs_speaker; test = load_test(npz); Codex BX-13); the registered headers of attn_ops / diag /
    neuron_energy; the run's own hash record = the files"""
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
    want = dict(mb['base'], epoch=1, seed=42, cond='F', neo_dend='none', neo_linrec=1)
    hand = dict(CFG_COMMON, epoch=1, **CFG_NEO, neo_dend='none', **CFG_DEFAULT)
    bad = {k: (cfg.get(k, '<missing>'), v) for k, v in list(want.items()) + list(hand.items()) if k not in cfg or not same(cfg[k], v)}
    if set(cfg) != set(want) | set(RUNSPEC):
        bad['<keys>'] = sorted(set(cfg) ^ (set(want) | set(RUNSPEC)))[:8]
    for k, tail in (('save_result_path', ''), ('save_log_path', '/log'), ('save_model_state_path', '/model_state')):
        if cfg.get(k) != d['dir'] + tail:
            bad[k] = cfg.get(k)
    if not same(cfg.get('model_params'), PARAMS['F'][0]) or not same(cfg.get('model_params_used'), PARAMS['F'][1]) \
            or not same(cfg.get('best_epoch'), int(d['best_epoch'])):
        bad['run'] = (cfg.get('model_params'), cfg.get('model_params_used'), cfg.get('best_epoch'))
    bv = cfg.get('best_val_acc')                              # Codex BX-13: = the main runs' checks
    if type(bv) is not float or f'{bv:.6f}' != d['val_acc_best']:
        bad['best_val_acc'] = (bv, d['val_acc_best'])
    dt = cfg.get('date')
    if not (type(dt) is str and re.fullmatch(r'\d{6}', dt) and dt == rel[1] and f'/SHD/{dt}/{dt}+' in d['dir']):
        bad['date'] = dt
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
    if open(os.path.join(lg, 'best_epoch.txt')).read().split() != [d['best_epoch'], d['val_acc_best']]:
        stop(f'{where}: best_epoch.txt differs from the row')                  # Codex BX-13
    if test is None:
        stop(f'{where}: the gate run folder check needs the SHD npz (--npz) for its test probabilities')
    probs_speaker(d, lg, test[0], test[1], where, f1=False)                   # Codex BX-13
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


def probs_speaker(d, lg, yte, sub, where, f1=True):
    """the run's test_probs.npz (shape, finite, row sums, units, labels = the npz test labels) reproduces the row's correct counts (all /
    unseen 4-5 / seen training speakers / speaker 9) and (f1) macro-F1 values; speaker_result.csv (the registered header) = the row and
    the speaker 4 / 5 accuracies; shared by the main runs and the gate run (Codex BX-13; the gate passes f1=False: its macro-F1 strings
    are already compared with the committed smoke row) -> (correct counts per subset, test_probs path)"""
    import numpy as np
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
    for key, val in (('macro_f1', macro_f1(Y, p)), ('macro_f1_unseen45', macro_f1(Y[u], p[u]))) if f1 else ():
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
    return k, tpp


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
    """the state dict is the registered model of condition c (key / shape / dtype signature KEYSIG[c]); the key-LIF buffers are the
    fixed values; F: no query tensors; S2: q_linear (D x 4D) and no query LIF; S2q: q_linear and the query-LIF buffers = the key-LIF
    values; S2 / S2q: no soma tensor, each soma-free site's tau buffer = 4 / 8 / 16 / 32; every floating tensor finite"""
    import torch
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for v in sd.values()):
        stop(f'{where}: {what} is not a state dict of tensors')
    if c not in KEYSIG or sd_sig(sd) != KEYSIG[c]:
        stop(f'{where}: {what} keys / shapes / dtypes are not the registered {c} model ({len(sd)} tensors)')
    if sorted(k for k in sd if 'k_lif' in k) != KLIF_KEYS:
        stop(f'{where}: {what} key-LIF tensors are not the registered ones')
    if any(sd[k].dtype != torch.float32 or sd[k].reshape(-1).tolist() != v for k, v in KLIF_VAL.items()):
        stop(f'{where}: {what} key-LIF buffers tau / b are not the fixed values (tau 2, b 1)')
    ql = sorted(k for k in sd if 'q_lif' in k)
    qn = sorted(k for k in sd if 'q_linear' in k)
    if c == 'F':
        if ql or qn:
            stop(f'{where}: {what} has query tensors {(ql + qn)[:4]} (F has none)')
    else:
        if qn != ['data_block.0.ssa.q_linear.weight'] or tuple(sd[qn[0]].shape) != QLIN:
            stop(f'{where}: {what} q_linear {qn} (want one {QLIN[0]} x {QLIN[1]} weight without bias)')
        if ql != (sorted(QLIF_VAL) if c == 'S2q' else []):
            stop(f'{where}: {what} query-LIF tensors {ql} (want {sorted(QLIF_VAL) if c == "S2q" else "none"})')
        if c == 'S2q' and any(sd[k].dtype != torch.float32 or sd[k].reshape(-1).tolist() != v for k, v in QLIF_VAL.items()):
            stop(f'{where}: {what} query-LIF buffers tau / b are not the key-LIF values (tau 2, b 1)')
        if any('soma' in k or '.pops.' in k for k in sd):
            stop(f'{where}: {what} has a soma / population tensor ({[k for k in sd if "soma" in k or ".pops." in k][:3]})')
        for m_ in SITES:
            t = sd.get(f'{m_}.tau')
            if t is None or t.dtype != torch.float32 or t.reshape(-1).tolist() != [4.0, 8.0, 16.0, 32.0]:
                stop(f'{where}: {what} {m_}.tau is not the registered branch time constants 4 / 8 / 16 / 32')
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
    """test-set firing (rho) of the key and value LIF from neuron_energy.csv"""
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
        if set(m) != {'note', 'runspec', 'delta', 'base'} or set(m['delta']) != {'seed', 'cond', 'neo_dend'} \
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
    want = dict(m['base'], seed=int(s), cond=c, neo_dend=DEND[c])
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
    return DIAG_HEAD_F if c == 'F' else [h for h in DIAG_HEAD_S2 if h != QLCOL or c == 'S2q']


def ne_bind(R, d, where):
    """Codex BX-05 (S2 / S2q): the file belongs to its RESULT row: every row kind 'lif', the path of its module (SITES 'neo', the rest
    'hippo') with that path's T and neurons_per_sample (NE_SHAPE); the mean rho of the 'neo' rows = RESULT rho_neo and of the 'hippo' rows
    = RESULT rho_hippo (the 6-decimal rounding of the row)"""
    for r in R:
        want = 'neo' if r['module'] in SITES else 'hippo'
        if r['kind'] != 'lif' or r['path'] != want or (r['T'], float(r['neurons_per_sample'])) != NE_SHAPE[want]:
            stop(f"{where}: neuron_energy.csv {r['module']}: kind {r['kind']}, path {r['path']}, T {r['T']}, neurons "
                 f"{r['neurons_per_sample']} (want lif, {want}, {NE_SHAPE[want]})")
    for pa, k in (('neo', 'rho_neo'), ('hippo', 'rho_hippo')):
        v = [float(r['rho']) for r in R if r['path'] == pa]
        m = sum(v) / len(v)
        if abs(m - fnum(d, k, where)) > 5e-7 * OUTWARD:
            stop(f'{where}: neuron_energy.csv mean {pa} rho {m:.7f} is not the RESULT {k}={d[k]}')


def ne_mods(c):
    return NE_MODS_F if c == 'F' else [m for m in NE_MODS_S2 if m != QLMOD or c == 'S2q']


def attn_check(ao, c, where, rho):
    """the attention counts of attn_ops.csv (report only) and their energies (6 decimals). The counts are estimates of the non-zero
    products over the T_h steps (both operands non-zero), not the dense GPU operation count (Codex BQ P2-3). Every judged condition has
    binary keys (hippocampus spikes): additions; q k^T <= N x the non-zero keys (rho_k T_h N C), A v <= N x the non-zero values
    (rho_v T_h N C), and q k^T = 0 implies A v = 0 (no relative bias: zero scores)"""
    if ao['n'] != '2264':
        stop(f'{where}: attn_ops.csv n {ao["n"]}')
    tol = 5e-7 * OUTWARD + 1e-9
    vmax = 100 * rho['v'] * NNZ * (1 + 1e-6) + 1e-6
    qk, av, au = (fnum(ao, x, f'{where} attn_ops.csv') for x in AO_HEAD[c][1:])
    kmax = 100 * rho['k'] * NNZ * (1 + 1e-6) + 1e-6
    if (min(qk, av, au) < 0 or qk > QK_MAX + 1e-6 or qk > kmax or av > vmax or (qk == 0 and av != 0)
            or abs(au - (qk + av) * 0.9e-6) > tol):
        stop(f'{where}: attn_ops.csv {c} values (adds {qk} (bound {kmax:.1f}) / {av} (bound {vmax:.1f}), uJ {au})')
    if qk == 0 or av == 0:
        FLAGS.append(f'{where}: attention adds q k^T {qk} / A v {av} (zero recorded; report only)')
    return dict(qk_adds=qk, av_adds=av, attn_uJ=au)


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
        k, tpp = probs_speaker(d, lg, yte, sub, where)        # Codex BX-13: shared with the gate run
        ne = read_csv(os.path.join(lg, 'neuron_energy.csv'), NE_HEAD, where)
        if [r['module'] for r in ne] != ne_mods(c):
            stop(f'{where}: neuron_energy.csv modules {[r["module"] for r in ne]} (want {ne_mods(c)})')
        for r in ne:
            finite_cols(r, where, 'neuron_energy.csv', skip=('module', 'kind', 'path'))
            for kk in ('rho', 'rho_syops'):
                if not 0 <= fnum(r, kk, f'{where} neuron_energy.csv') <= 1:
                    stop(f'{where}: neuron_energy.csv {r["module"]} {kk}={r[kk]} outside [0, 1]')
        ne_bind(ne, d, where)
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
                if kk.startswith(('fr:', 'silent:', 'frk')) and not 0 <= fv <= 1:
                    stop(f'{where}: diag.csv epoch {r["epoch"]} {kk}={v} outside [0, 1]')
        for e in range(50):                                   # the diag validation accuracy = the epoch log (.6g vs .6f)
            if abs(float(dg[e + 1]['val_acc']) - float(bl[e]['val_acc'])) > 1e-6 * OUTWARD:
                stop(f'{where}: diag.csv epoch {e} val_acc {dg[e + 1]["val_acc"]} differs from best_log_0.csv {bl[e]["val_acc"]}')
        brow, r0 = dg[int(d['best_epoch']) + 1], dg[0]
        e = dict(spk4=k['spk4'] / int(sub['spk4'].sum()), spk5=k['spk5'] / int(sub['spk5'].sum()), attn=at,
                 diag_best={kk: float(v) for kk, v in brow.items() if kk.startswith(('fr:', 'silent:', 'frk'))},
                 q_norm_start=float(r0['q_norm']), q_norm_best=float(brow['q_norm']))
        nd = {r['module']: float(r['rho']) for r in ne}             # the registered activity check: test firing of the tested weights
        e['test_fire'] = {m_: nd[m_] for m_ in SITES + ((QLMOD,) if c == 'S2q' else ())}
        # the tested weights are checkpoint.pth (the first best speaker-9 validation epoch); best+model.pt = the last epoch
        w = torch.load(ck, map_location='cpu')
        check_sd(w, c, where, 'checkpoint.pth')
        check_sd(torch.load(bm, map_location='cpu'), c, where, 'best+model.pt')
        kt = w['data_block.0.ssa.k_lif.neuron.tau']
        e['k_lif_tau'] = float(kt.reshape(-1)[0]) if kt.numel() else None
        # Codex BX-15 (report only; = the MIT-BIH judge's description): |W_q[:, k D:(k + 1) D]|_F^2 / |W_q|_F^2 in the tested weights
        # (checkpoint.pth); the squared sum must be finite and > 0
        Wq = w['data_block.0.ssa.q_linear.weight'].double()
        tq = float(Wq.pow(2).sum())
        if not (math.isfinite(tq) and tq > 0):
            stop(f'{where}: checkpoint.pth q_linear squared sum {tq} (want finite > 0)')
        e['branch_share'] = [float(Wq[:, j * QLIN[0]:(j + 1) * QLIN[0]].pow(2).sum()) / tq for j in range(4)]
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


def act_check(ext):
    """the registered activity check (both too low and too high): the test firing (neuron_energy.csv rho; the tested weights
    checkpoint.pth) of the three soma-free sites (4 branches pooled) in [ACT_LO, ACT_HI] in every seed of S2 and S2q, and S2q's query LIF
    too -> 'pass' per condition; else 'fail' (the labels using that condition are withheld; the numbers stand)"""
    o = {}
    for c, mods in (('S2', SITES), ('S2q', SITES + (QLMOD,))):
        per = {s: {m_: ext[(c, s)]['test_fire'][m_] for m_ in mods} for s in SEEDS}
        bad = [(s, m_, v) for s, r in per.items() for m_, v in r.items() if not ACT_LO <= v <= ACT_HI]
        o[c] = dict(result='pass' if not bad else 'fail', per_seed=per, outside=bad, bounds=[ACT_LO, ACT_HI])
    return o


def _label(c, shown, reversed_, none, tail=''):
    v = reading(c)
    lab = shown if v == 'shown' else reversed_ if v == 'reversed' else none + (
        ' (adoption bar A passed only; no accuracy claim)' if v == 'bar only' else
        ' (reverse adoption bar B passed only; no accuracy claim)' if v == 'reverse bar only' else
        ' (an adoption bar lies within the energy rounding: bar reading withheld; the accuracy verdict stands)' if v == 'bar withheld'
        else '')
    return lab + tail


def _act_tail(act, keys):
    return '; activity ' + ', '.join(f"{k} {act[k]['result']}" for k in keys) if act else ''


def soma_label(g1, act):
    """G1 = S2 - Q1: the soma-free network (self-firing, resetting branches at every site, 4 spike streams, per-branch BN, no soma) vs
    Q1 (the stage-1 network: non-resetting branches and the soma kept; the query reads only the last site's 4 branch states); the same
    parameter count and query projection form; not a single-factor test (Codex BX2-11)"""
    tail = (f"; the same parameter count ({PARAMS['S2'][0]:,} / {PARAMS['S2'][1]:,} used) and query projection form (BN(Linear(4D, D)), "
            "graded); Q1 keeps the non-resetting branches and the soma (its query reads the last site's branch states only), S2 has "
            "self-firing, resetting branches: the branch dynamics and reset, the 4 spike streams through the shared W_i, per-branch BN and "
            "the removal of the soma and its mixing change together (not a single-factor test); S2 runs the sequential loop, Q1 the linear "
            f"recurrence (an implementation path, not the same arithmetic as S2) [S2 - Q1 {g1['mean_d']:+.3f} %p, energy x{g1['energy_x']:.4f}, reading {reading(g1)}{_act_tail(act, ('S2',))}]")
    if act and act['S2']['result'] != 'pass':
        return 'G1 label withheld: S2 activity outside the registered bounds (the numbers stand)' + tail
    return _label(g1,
                  f'{SETTING}: the soma-free Neocortex with self-firing branches (S2) is clearly better than the soma-kept branch-state '
                  'readout (Q1)',
                  f'{SETTING}: the soma-kept branch-state readout (Q1) is clearly better than the soma-free Neocortex (S2)',
                  f'{SETTING}: no clear difference between the soma-free Neocortex (S2) and the soma-kept branch-state readout (Q1) (not an '
                  'equivalence)', tail)


def reference_label(g2, act):
    tail = (f"; S2 has +{PARAMS['S2'][0] - PARAMS['F'][0]:,} parameters vs F [S2 - F {g2['mean_d']:+.3f} %p, energy "
            f"x{g2['energy_x']:.4f}, reading {reading(g2)}{_act_tail(act, ('S2',))}]")
    if act and act['S2']['result'] != 'pass':
        return 'G2 label withheld: S2 activity outside the registered bounds (the numbers stand)' + tail
    return _label(g2,
                  f'{SETTING}: the soma-free Neocortex (S2) is clearly better than the reference F (q = BN(soma membrane))',
                  f'{SETTING}: the reference F is clearly better than the soma-free Neocortex (S2)',
                  f'{SETTING}: no clear difference between the soma-free Neocortex (S2) and the reference F (not an equivalence)', tail)


def spike_label(g3, act):
    """G3 = S2 - S2q: graded vs spike query on the soma-free network (positive = graded better); same parameters"""
    tail = (f"; same parameters (the query LIF has none) [S2 - S2q {g3['mean_d']:+.3f} %p, energy x{g3['energy_x']:.4f}, reading "
            f"{reading(g3)}{_act_tail(act, ('S2', 'S2q'))}]")
    if act and 'fail' in (act['S2']['result'], act['S2q']['result']):
        return 'G3 label withheld: S2 or S2q activity outside the registered bounds (the numbers stand)' + tail
    return _label(g3,
                  f'{SETTING}: on the soma-free Neocortex the graded query (S2) is clearly better than the same query through a query LIF (S2q)',
                  f'{SETTING}: on the soma-free Neocortex the spike query (S2q) is clearly better than the graded query (S2)',
                  f'{SETTING}: no clear difference between the graded (S2) and the spike (S2q) query on the soma-free Neocortex (not an '
                  'equivalence)', tail)


def fmt(c):
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f" | {c['energy_x']:.4f}x | {c['bar']} | {c['bar_rev']} | {reading(c)}" if 'energy_x' in c else ' | | | |'
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {c['accuracy_verdict']}{e} |"


def fmt_rep(c):
    """a report-only row: per-seed gaps, mean, sign counts, energy ratio (no verdict)"""
    ds = ' / '.join(f'{x:+.2f}' for x in c['d'])
    e = f"{c['energy_x']:.4f}x" if 'energy_x' in c else ''
    return f"| {c['name']} | {ds} | {c['mean_d']:+.3f} | {c['pos']} / {c['neg']} | {e} |"


REG = (('G1', 'S2', 'Q1'), ('G2', 'S2', 'F'), ('G3', 'S2', 'S2q'))
REP = (('S2', 'Q0'), ('S2q', 'Q2'), ('S2q', 'F'), ('S2q', 'Q1'), ('S2', 'D'), ('S2', 'L'), ('Q1', 'F'))
INTER = ('S2', 'S2q', 'Q1', 'Q2')   # Codex BX (design section, G1 / L1): report-only interaction (S2 - S2q) - (Q1 - Q2)


def interaction(R, names=INTER):
    """Codex BX (report only): (A - B) - (C - D) per seed on the exact correct counts (%p of 2264) = how much the query-LIF gap
    differs between the soma-free network (S2 - S2q) and the stage-1 readout (Q1 - Q2); same seeds, no verdict, bar or label"""
    a, b, c, e = names
    d = [Fraction(100 * ((R[(a, s)]['_k'] - R[(b, s)]['_k']) - (R[(c, s)]['_k'] - R[(e, s)]['_k'])), 2264) for s in SEEDS]
    m = sum(d) / len(d)
    return dict(name=f'({a} - {b}) - ({c} - {e})', d=[float(x) for x in d], d_exact=[str(x) for x in d], mean_d=float(m),
                mean_exact=str(m), pos=sum(x > 0 for x in d), neg=sum(x < 0 for x in d), n=len(d))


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
            g = gate(a.gate_raw, a.ref, a.sha, os.path.join(os.path.dirname(os.path.realpath(a.log_root)), GS), test=load_test(a.npz))
    S = load_stored(a.stored, a.stored31)
    fa = stored_attn(a.stored_dec)
    N = parse(a.raw, NEWC, a.sha, os.path.basename(a.raw))
    R = {**S, **N}
    macs = {f'{c} seed {s}': R[(c, s)]['MAC_op_M'] for c in NEWC + ('F', 'Q1') for s in SEEDS}
    bad = {k: v for k, v in macs.items() if v != MAC_REG[k.split()[0]]}
    if bad:                                  # a structural check (firing-independent): the new rows are the registered structure
        stop(f'MAC counts differ from the registered ones {MAC_REG}: {bad}')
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
    P_int = interaction(R)
    rep = [cmp_report(R, x, y, k) for _, x, y in REG for k in ('acc_unseen45', 'macro_f1')]
    act = act_check(ext) if ext else None
    registered = (not a.rows_only) and code is True
    if registered:
        labels = dict(soma_label=soma_label(C['G1'], act), reference_label=reference_label(C['G2'], act),
                      spike_label=spike_label(C['G3'], act))
    else:                                    # Codex BQ P1-3: no label outside a registered reading (the numbers and verdicts only)
        labels = {k: 'not a registered reading: no label' for k in ('soma_label', 'reference_label', 'spike_label')}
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
               mac_counts=macs, mac_registered=dict(MAC_REG), report_only=P, interaction=P_int, report_only_subsets=rep,
               activity=act if act else 'not checked (rows only)', labels=labels)
    cells = {}
    for c in ('F', 'Q1') + NEWC + ('Q0', 'Q2', 'L', 'D', 'S'):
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
            db = {s: ext[(c, s)]['diag_best'] for s in SEEDS}
            v.update(acc_spk4=st.mean(100 * ext[(c, s)]['spk4'] for s in SEEDS), acc_spk5=st.mean(100 * ext[(c, s)]['spk5'] for s in SEEDS),
                     attn_uJ_aux=st.mean(ext[(c, s)]['attn']['attn_uJ'] for s in SEEDS),
                     attn_per_seed={s: ext[(c, s)]['attn'] for s in SEEDS}, q_norm_best=[ext[(c, s)]['q_norm_best'] for s in SEEDS],
                     k_lif_tau=[ext[(c, s)]['k_lif_tau'] for s in SEEDS],
                     test_fire={s: ext[(c, s)]['test_fire'] for s in SEEDS},
                     branch_fire_best={m_: [st.mean(db[s][f'frk{k}:{m_}'] for s in SEEDS) for k in range(4)] for m_ in SITES},
                     silent_best={m_: st.mean(db[s][f'silent:{m_}'] for s in SEEDS) for m_ in SITES},
                     branch_share={s: ext[(c, s)]['branch_share'] for s in SEEDS})
        cells[c] = v
    out['cells'] = cells
    if ext:                                                  # report only: syops + attention relative to F
        fs = cells['F']['syn_energy_uJ'] + fa
        out['attention_inclusive_ratio'] = {c: (cells[c]['syn_energy_uJ'] + cells[c]['attn_uJ_aux']) / fs for c in NEWC}
    mf = dict(sha=a.sha, npz_sha256=NPZ_SHA, raw_sha256=sha256(a.raw), stored_raw_sha256=STORED_RAW_SHA,
              stored31_raw_sha256=STORED31_RAW_SHA, weights=wl, runs=man) if man else None
    L = ['# qa35 SHD judge (dendrite proposal stage 2: soma-free Neocortex S2 / S2q vs Q1 / F)', '',
         ('**NOT a registered reading** (' + ('rows only' if a.rows_only else 'no code check') + ')' if not registered else
          f'sha {a.sha} ({TAG}); code = {BASE_SHA} + the registered change; gate re-checked ({g["rows"]} row, {g["fields"]} fields); '
          f'artifacts verified ({len(man)} new runs, manifest.json); weight list {wl["files"]} files re-hashed; stored qa30 rows sha256 '
          f'{STORED_RAW_SHA[:12]}, qa31 rows {STORED31_RAW_SHA[:12]}; key = official test accuracy (%p); tested weights = checkpoint.pth '
          '(the first best speaker-9 validation epoch)'), '',
         '| comparison | per seed (%p) | mean | + / - | accuracy verdict | energy A / B | bar A | bar B | reading |',
         '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {gk} " + fmt(c)[1:] for gk, c in C.items()]
    L += ['', '## registered labels' if registered else '## labels (none: not a registered reading)', '',
          f"- G1 soma label (S2 - Q1): {labels['soma_label']}",
          f"- G2 reference label (S2 - F): {labels['reference_label']}",
          f"- G3 spike label (S2 - S2q, positive = graded better): {labels['spike_label']}", '',
          f"MAC counts: every new row {MAC_REG['S2']} M (registered; stored F {MAC_REG['F']}, Q1 {MAC_REG['Q1']})", '',
          'activity (registered, test firing in [' + f'{ACT_LO}, {ACT_HI}]): '
          + (', '.join(f"{k} {act[k]['result']}" for k in ('S2', 'S2q')) if act else 'not checked (rows only)')]
    if act:
        for c in NEWC:
            L.append(f'- {c} test firing (%), seeds {" / ".join(SEEDS)}: ' + '; '.join(
                f"{m_} " + ' / '.join(f"{100 * act[c]['per_seed'][s][m_]:.3g}" for s in SEEDS) for m_ in act[c]['per_seed'][SEEDS[0]]))
    L += ['', 'Report only (no verdict, bar or reading):', '', '| comparison | per seed (%p) | mean | + / - | energy A / B |',
          '|---|---|---|---|---|'] + [fmt_rep(c) for c in P.values()]
    L += ['', f"Report-only interaction {P_int['name']} (how much the query-LIF gap differs between the soma-free network and the "
          f"stage-1 readout; no verdict): per seed {' / '.join(f'{x:+.3f}' for x in P_int['d'])} %p, mean {P_int['mean_d']:+.3f} %p, "
          f"> 0 / < 0 / n {P_int['pos']} / {P_int['neg']} / {P_int['n']}."]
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
        L += ['', 'Per-branch firing at the tested epoch (report only; diag.csv, the first 256 validation samples; 5-seed means, tau 4 / 8 / '
              '16 / 32; silent = units that never fire):']
        for c in NEWC:
            for m_ in SITES:
                bf = cells[c]['branch_fire_best'][m_]
                L.append(f"- {c} {m_}: " + ' / '.join(f'{100 * x:.3g}' for x in bf) + f" %, silent {100 * cells[c]['silent_best'][m_]:.3g} %")
        L += ['', 'W_q branch-block weight shares (tau 4 / 8 / 16 / 32; checkpoint.pth; report only, a weight-size description, not a '
              'utility measure; Codex BX-15):']
        for c in NEWC:
            for s_ in SEEDS:
                L.append(f'- {c} seed {s_}: ' + ' / '.join(f'{x:.3f}' for x in cells[c]['branch_share'][s_]))
        air = out['attention_inclusive_ratio']
        L += ['', 'Attention products (report only; not in syops; estimates of the non-zero products over the T_h steps, not the dense GPU '
              'operation count; binary keys = additions at 0.9 pJ): F (stored qa30 mean) ' + f'{fa:.4f} uJ; '
              + '; '.join(f"{c} {cells[c]['attn_uJ_aux']:.4f} uJ" for c in NEWC),
              '(syops + attention) / F: ' + '; '.join(f'{c} x{air[c]:.4f}' for c in NEWC)]
    L += ['', 'Energy: syops synaptic estimate (0.9 pJ AC, 4.6 pJ MAC); the soma-free sites are counted as 4 D LIF units each by the '
          'neuron recorder; q k^T and A v are not counted by syops. Time and memory (the user\'s stated reason) are measured separately '
          '(qa35_efficiency.py), not here.', '',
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
        if a.gate_log_root and not a.npz:
            stop('--gate --gate_log_root: the gate run folder check needs the SHD npz (--npz) for its test probabilities (Codex BX-13)')
        return gate(a.raw, a.ref, a.sha, a.gate_log_root or None, test=load_test(a.npz) if a.gate_log_root else None)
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
