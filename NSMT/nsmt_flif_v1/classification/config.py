import os

# os.environ['CUBLAS_WORKSPACE_CONFIG'] =':4096:8'

import torch
import pandas as pd
from scipy.io import arff

from matplotlib import pyplot as plt
import numpy as np

import time
import argparse
import random

import torch.backends


def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.random.initial_seed()  
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if use multi-gpu
    torch.backends.cudnn.deterministic = True # reduce operation speed
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # os.environ['TF_ENABLE_ONEDNN_OPTS'] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    # torch.cuda.set_rng_state(seed)
    # torch.set_rng_state(seed)
    torch.use_deterministic_algorithms(True)
    
def set_seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


# def parse_arguments(args):
def parse_arguments():
    
    parser = argparse.ArgumentParser(description='the hyperparameters for training')
    
    parser.add_argument('--model', default='myModel')
    parser.add_argument('--seed', dest='seed', type=int, default=42)
    parser.add_argument('--config', dest='config', default=None, help='If you have config file, input the file path')
    parser.add_argument('--saved_epoch', dest='saved_epoch', nargs='+', type=int, default=[1, ], help='The epoch number saved as check point')
    
    save_arg = parser.add_argument_group("save information")
    save_arg.add_argument('--tag', dest='tag', nargs='+')
    save_arg.add_argument('-s', '--save', dest='best_save', action='store_true', help='Save best model state')
    save_arg.add_argument('--print_epoch', nargs='?', type=int, default=5, help='Epoch print infomation period')
    save_arg.add_argument('--log_dir', nargs='?', default='../results/ECG/result', help='The directory name to save log file \n\t default: %(default)s')
    save_arg.add_argument('--save_patience', dest='save_log_patience', nargs='?', type=int, default=2)
    
    save_arg.add_argument('--test', dest='test', action='store_true', help='If true, model is tested after training.')
    save_arg.add_argument('--tsne', dest='tsne', action='store_true', help='If true, the emb of model is visualized.')
    save_arg.add_argument('--only_path_test', dest='only_path_test', action='store_true', help='If true, the time path of model is tested.')
    
    train_arg = parser.add_argument_group("training parameters")
    train_arg.add_argument('-nd', '--num_device', dest='num_device', nargs='?', type=int, choices=[0, 1, 2, 3, 4, 5], default=0, help='Device number : [0, 1, 2, 3] (default: %(default)s)')
    train_arg.add_argument('-e', '--epoch', dest='epoch', nargs='?', type=int, default=50, help='# of total epoch')
    train_arg.add_argument('--warm_up_epoch', dest='warm_up_epoch', nargs='?', type=int, default=100, help='# of total epoch for pre-training')
    train_arg.add_argument('-bs', '--batch_size', dest='batch_size', nargs='?', type=int, default=128, help='Batch size')
    train_arg.add_argument('-lr', '--learning_rate', dest='lr', nargs='?', type=float, default=1e-4, help='Learning rate')
    train_arg.add_argument('--max_lr', dest='max_lr', nargs='?', type=float, default=0.001, help='maximum learning rate in cosine lr scheduler')
    train_arg.add_argument('--scheduler', dest='scheduler', nargs='?', type=str, choices=['step', 'lambda', 'exponential', 'cosine', 'reduce'], default='reduce', help='scheduler (default: %(default)s)')
    # MODI 2026-11-20 (hyperparameter range 1): weight decay only on parameters with >= 2 dimensions (the BatchNorm weights / biases
    # and any bias get none; timm's rule; utils.make_adamw). 0 = every parameter decays, as before.
    train_arg.add_argument('--wd_exclude_1d', type=int, choices=[0, 1], default=0)
    # MODI 2026-11-20 (hyperparameter range 1; ETT, train_forecast.py only): validations per epoch, evenly spaced over the training
    # steps; the best checkpoint and early stopping use all of them, the lr scheduler still steps on the end-of-epoch validation.
    # 1 = once per epoch, as before.
    train_arg.add_argument('--val_per_epoch', type=int, default=1)
    # MODI 2026-11-23 (hyperparameter range 2): learning-rate warmup in epochs. < 0 (default) = unchanged: train.py keeps the timm
    # cosine warmup of int(0.2 * epochs) epochs, train_forecast.py has none. >= 0: train.py (cosine) uses int(value) warmup epochs
    # (0 = none); train_forecast.py raises the lr linearly from lr / W to lr over the first W = round(value * steps per epoch)
    # optimizer steps (0 < value <= 1 only). The run folder gains _wu<value>.
    train_arg.add_argument('--lr_warmup', type=float, default=-1.0)
    train_arg.add_argument('--weight_decay', dest='weight_decay', nargs='?', type=float, default=1e-4)   # stage 9: was type=int (a CLI value could not be parsed); default unchanged
    # MODI 2026-12-05 (head weight decay, user decision 12-05): weight decay of the forecasting head's weights only (Forecaster.head,
    # train_forecast.py; utils.make_adamw), end-to-end; needs --wd_exclude_1d 1. Unset (None): the head decays with --weight_decay,
    # as before. Set: the run folder gains _hwd<value>.
    train_arg.add_argument('--head_wd', type=float, default=None)
    # MODI 2026-12-10 (MIT-BIH with the ETT recipe): dropout on the pooled feature in front of the classification head (train.py,
    # model.myModel._pool); 0 (default) = unchanged. Set: the run folder gains _hdo<value>. train_forecast.py / train_ad.py refuse it
    # (they have their own --head_dropout for the forecasting head).
    train_arg.add_argument('--cls_head_dropout', type=float, default=0.0)
    train_arg.add_argument('--num_workers', dest='num_workers', nargs='?', type=int, default=8)

    model_arg = parser.add_argument_group("Transformer parameters")
    model_arg.add_argument('--alpha', dest='alpha', nargs='?', type=float, default=0.1, help='hyperparameter for gating')
    model_arg.add_argument('-emb', '--embedding_dim', dest='embed_dim', nargs='?', type=int, default=256, help='d_model in transformer')
    model_arg.add_argument('-nh', '--num_heads', dest='num_heads', type=int, default=8, help='num of heads in self-attention layer')
    model_arg.add_argument('--layers', dest='num_layers', nargs='?', type=int, default=1, help='number of encoder layers')
    model_arg.add_argument('--time_layers', dest='time_num_layers', nargs='?', type=int, default=2, help='number of layers in neocortex')
    # model_arg.add_argument('--num_patches', dest='num_patches', type=int, default=64, help='number of patches in Data Stream (default: %(default)s)')
    model_arg.add_argument('--patch_size', dest='patch_size', type=int, default=16, help='patch size in data stream')
    model_arg.add_argument('--mlp_ratios', dest='mlp_ratios', type=float, default=4)
    model_arg.add_argument('--patch_stride', dest='stride', type=int, default=9)
    model_arg.add_argument('--connect_f', dest='connect_f', nargs='?', choices=['ADD', 'AND', 'IAND'], default='IAND', help='the types of residual connection in SNN')
    model_arg.add_argument('--gating', dest='gating', default='original', help='gating type')
    model_arg.add_argument('--attn', dest='attn', nargs='?', default='MSSA', choices=['SSA'],)
    model_arg.add_argument('--keep_ratio', nargs='?', type=float, default=0.15)
    # MODI 2026-11-20 (aux-target memory check, user decision 11-20): the reconstruction aux pairs the Neocortex output of token i
    # with the target token i - aux_shift (0 = token i itself, unchanged; > 0 = a past patch; < 0 = a future patch). Dual-path myModel.
    model_arg.add_argument('--aux_shift', type=int, default=0)
    
    snn_arg = parser.add_argument_group("snn parameters")
    snn_arg.add_argument('-T', '--time_steps', dest='time_steps', nargs='?', type=int, default=4, help='Total time steps for SNN simulation (default: %(default)s)')
    snn_arg.add_argument('-b', '--bias', dest='bias', action=argparse.BooleanOptionalAction, help='spiking neuron bias (option: `--no-bias`)')
    snn_arg.add_argument('-spk', '--spk_encoding', dest='spk_encoding', action='store_true', help='spike encoding')
    snn_arg.add_argument('--roll_mode', dest='roll_mode', choices=['none','sine','rand'], default='none', help='Hippocampus spike encoding: none(repeat) | sine(raised-cosine shift, APE-like) | rand(random past-token selection, time order preserved)')
    snn_arg.add_argument('--neo_recurrent', dest='neo_recurrent', action='store_true', default=False, help='P1: re-entrant recurrent Neocortex (Zipser attractor)')
    snn_arg.add_argument('--neo_rec_gate', dest='neo_rec_gate', action='store_true', default=False, help='learnable recurrence gate g (init 0): stable feedforward superset, fixes classification instability')
    snn_arg.add_argument('--neo_legacy', dest='neo_legacy', action='store_true', default=False, help='review 8.1: use OLD separate passive/active classes instead of exact-passive-superset NeoLayer (default: exact)')
    snn_arg.add_argument('--no_neo', dest='no_neo', action='store_true', default=False, help='ablation: Hippocampus only (no Neocortex / Memory Replay / low-pass aux)')
    snn_arg.add_argument('--grad_clip', dest='grad_clip', type=float, default=0.0, help='gradient clipping max_norm (0=off) for recurrent BPTT stability')
    snn_arg.add_argument('--neo_tau', dest='neo_tau', type=float, default=2.0, help='Neocortex memory time-constant (recurrent attractor leak)')
    # nsmt_flif_v1: neocortex-path neuron replacement (defaults = the ECG model)
    snn_arg.add_argument('--neo_neuron', choices=['sj_lif', 'lif', 'flif', 'sel_flif', 'pop_flif', 'pop_lif', 'popk_lif', 'popk_flif'], default='sj_lif',
                         help='neocortex neurons: sj_lif = spikingjelly LIF (ECG model); lif = spikeDE LIF (control); flif = spikeDE f-LIF')
    snn_arg.add_argument('--neo_where', choices=['both', 'mlp'], default='both',
                         help='both = encoding_neo LIF + time_block LIFs; mlp = time_block only (all on the token axis)')
    snn_arg.add_argument('--neo_alpha', type=float, default=0.5, help='f-LIF fractional order (spikeDE default)')
    snn_arg.add_argument('--fde_method', choices=['pred', 'gl'], default='pred')
    snn_arg.add_argument('--fde_step', type=float, default=1.0)
    snn_arg.add_argument('--fde_memory', type=int, default=0, help='0 = full history')
    # stage 6 (MODI 2026-10-19): population f-LIF branches and the bidirectional neocortex
    snn_arg.add_argument('--pop_taus', type=str, default='4,8,16,32', help='pop_flif: branch time constants (soma uses --neo_tau)')
    snn_arg.add_argument('--stream_rev', action='store_true', default=False,
                         help='MODI 2026-10-24: popk streams feed the hippocampus steps in reverse tau order (order control)')
    snn_arg.add_argument('--neo_stream_fuse', choices=['none', 'mx'], default='none',
                         help="MODI 2026-10-24: with --neo_bidir and popk streams, fuse the two token directions per stream from the charges")
    snn_arg.add_argument('--neo_bidir', action='store_true', default=False,
                         help='stage 6: second neocortex over the reversed token axis, fused with the forward one by OR')
    # stage 7: --model neoMixer (attention replaced by the neocortex network; --layers = blocks, --time_layers = mixer layers)
    snn_arg.add_argument('--mixer', choices=['none', 'lif', 'flif', 'pop_flif', 'lif_rec', 'sj_lif', 'pop_lif', 'pop_rec', 'popg_lif', 'popg_flif', 'popk_lif', 'popk_flif'], default='pop_flif')
    snn_arg.add_argument('--mixer_bidir', action='store_true', default=False)
    # stage 9 (MODI 2026-10-19): CinC 2017 / SHD, Spikformer-style Hippo-only, population calibration (see train_rhythm.py)
    snn_arg.add_argument('--hippo_ssa', action='store_true', default=False, help='Hippo-only with Spikformer-style token self-attention')
    snn_arg.add_argument('--hippo_T', type=int, default=0, help='hippocampus repetitions (0 = number of tokens; only hippo_ssa / hippo_xattn may differ)')
    # MODI 2026-10-21 (stage 9 cause-separation): 1-B position, 1-C hippocampus T_h with token cross-attention over neocortex tokens
    snn_arg.add_argument('--ssa_pe', type=int, choices=[0, 1], default=1, help='relative position bias in SSA / hippo_xattn (0 = none)')
    snn_arg.add_argument('--pos_emb', action='store_true', default=False, help='learned absolute position in the hippocampus / mixer embedding')
    snn_arg.add_argument('--mixer_comb', choices=['or', 'xattn', 'xattn_ch', 'lin', 'linmem', 'linmx', 'xattnmem', 'linxor'], default='or',
                         help='MODI 2026-10-21 BiX: how the two mixer directions are combined (OR, or token-axis cross-attention q = forward, k/v = reverse)')
    snn_arg.add_argument('--attn_bn', action='store_true', default=False, help='BN in front of the SSA attention neuron (spk_ssa_abn)')
    snn_arg.add_argument('--attn_score', choices=['dot', 'xnor_log'], default='dot',   # MODI 2026-11-18 (coupling attention test)
                         help='SSA / hippo_xattn score: dot = q.k*dim^-0.5 + learned relative bias; xnor_log = XNOR + Log-PE (Lv et al. NeurIPS 2025)')
    snn_arg.add_argument('--hippo_xattn', action='store_true', default=False, help='hippocampus T_h repeats with token cross-attention (q = hippocampus, k/v = neocortex tokens)')
    # MODI 2026-10-26 (B): Spikformer-style self-attention kept + the neocortex tokens as extra keys / values; gradient share; memoryless control
    snn_arg.add_argument('--hippo_xattn_mode', choices=['replace', 'cat', 'query'], default='replace',
                         help='replace = neocortex keys / values instead of the own ones (1-C); cat = own + neocortex keys / values; query = neocortex queries, own keys / values (MODI 2026-10-30)')
    snn_arg.add_argument('--neo_grad', type=float, default=0.5, help='task-gradient share to the neocortex (0.5 = the ECG code)')
    snn_arg.add_argument('--neo_memoryless', action='store_true', default=False,
                         help='every token runs through the neocortex as its own 1-step sequence (no state crosses tokens)')
    snn_arg.add_argument('--neo_query_u0', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-10 (condition U): 1 = no Neocortex neuron / layer runs; the memd queries are q_bn(u0), u0 = the '
                              'Neocortex embedding input current BN(emb_linear(token)) (pop LIF memd query model only); 0 = unchanged')
    # MODI 2026-12-15 (user request 12-15 item 1 (가); pop LIF memd query model only; defaults = unchanged)
    snn_arg.add_argument('--neo_late_fuse', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-15: 1 = late additive fusion: queries q_bn(u0) (the current token, as --neo_query_u0), the Neocortex '
                              'state (last-layer reset-before soma membrane) added after attention: proj neuron reads BN(W_proj a) + BN(state); '
                              'with --neo_memoryless the memoryless state; 0 = unchanged')
    snn_arg.add_argument('--neo_qpos', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-15 (position-only control): 1 = with --neo_memoryless, a learned absolute position vector per token '
                              '(zeros at the start) is added to the Neocortex membrane before q_bn; 0 = unchanged. MODI 2026-12-29 (qa39): '
                              'without --neo_memoryless the vector is added to the carried state')
    snn_arg.add_argument('--neo_mtq', choices=['none', 'member', 'soma'], default='none',
                         help='MODI 2026-12-21 (multi-timescale query, qa22 / E24; pop LIF memd query model only): the K branches of the last '
                              'Neocortex layer go to K contiguous blocks of query channels; member = block k queries with branch k state '
                              '(MQ-m), soma = the soma of each unit reads its block branch only, the query stays the reset-before soma '
                              'membrane (MQ-s); none = unchanged')
    # MODI 2026-12-23 (qa27 M_cal)
    snn_arg.add_argument('--neo_mcal', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-23 (qa27 M_cal; pop LIF memd query model with --neo_memoryless only): 1 = a fixed input gain per '
                              'Neocortex spiking site, set once before training from training batches only so that the memoryless initial '
                              'firing matches the state-carrying initial firing (mcal.py); 0 = unchanged')
    # MODI 2026-12-23 (qa27 M_cal) end
    # MODI 2026-12-23 (qa29 X1): QKs, keys from the Neocortex (pop LIF spike-readout query model rd_pop_lif_spk only; 0 = unchanged)
    snn_arg.add_argument('--neo_key_neo', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-23 (qa29 X1, QKs): 1 = the attention keys also come from the Neocortex soma spikes (k_linear -> '
                              'k_bn -> k_lif at every T_h step, replacing the hippocampus keys; values stay hippocampus); spike-readout '
                              'query model only (Qs = rd_pop_lif_spk); 0 = unchanged')
    # MODI 2026-12-23 (qa31 / E33, dendrite proposal stage 1; pop LIF memd query model only; 'none' = unchanged)
    snn_arg.add_argument('--neo_qform', choices=['none', 'soma_proj', 'branch_proj', 'branch_proj_lif'], default='none',
                         help='MODI 2026-12-23 (qa31): the query of every hippocampus attention block on the pop LIF memd query model: '
                              'soma_proj (Q0) = BN(Linear(D, D)(last-layer reset-before soma membrane)); branch_proj (Q1) = BN(Linear(4D, D)'
                              '(the last layer\'s 4 branch states, flattened branch-major)); branch_proj_lif (Q2) = Q1 + a query LIF over the '
                              'T_h steps (spikes); graded Q0 / Q1 copied to the T_h steps; none = unchanged (BN of the soma membrane)')
    # MODI 2026-12-24 (qa32 / E34, key from the Neocortex membrane; pop LIF memd query model only; 'none' = unchanged)
    snn_arg.add_argument('--neo_key_mem', choices=['none', 'graded', 'lif'], default='none',
                         help='MODI 2026-12-24 (qa32): the attention keys of every hippocampus attention block of the pop LIF memd query '
                              'model come from the soma membrane the query reads: graded (K_m) = BN(k_linear(membrane)) once per token, '
                              'copied to the T_h steps; lif (K_ms) = the existing key LIF over those copies (spikes); values stay '
                              'hippocampus; none = unchanged (hippocampus keys)')
    # MODI 2026-12-24 (qa33 / E35, Codex BP C-ii: causal attention mask; 0 = unchanged)
    snn_arg.add_argument('--attn_causal', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-24 (qa33): 1 = every hippocampus attention block keeps only key tokens j <= query token i '
                              '(the existing attn_window = -1 band, multiplied into the scores; no softmax, so no -inf mask); '
                              'myModel only; 0 = unchanged (no mask)')
    # MODI 2026-12-27 (qa36 / E38, research question 1; pop LIF memd query model (F) only; 'none' / 0 = unchanged)
    snn_arg.add_argument('--rr_mode', choices=['none', 'fb', 'nou', 'inj'], default='none',
                         help='MODI 2026-12-27 (qa36): repeated retrieval (retrieval.py): fb = every extra search reads the Neocortex '
                              'on U + alpha mean_T(H of the previous search), nou = alpha mean_T(H) without U, inj = one search on '
                              'U + alpha mean_T(E); E (the attention-free hippocampus embedding) and its K / V are reused by every '
                              'search; none = unchanged')
    snn_arg.add_argument('--rr_r', type=int, default=1,
                         help='MODI 2026-12-27 (qa36): extra searches in training (fb / nou: >= 1; inj: 0); unused with rr_mode none')
    snn_arg.add_argument('--rr_alpha', type=float, default=0.25,
                         help='MODI 2026-12-27 (qa36): the fixed (not learned) feedback / injection gain alpha; unused with rr_mode none')
    snn_arg.add_argument('--val_only', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-27 (qa36): 1 = validation only: MIT-BIH needs --mitbih_val and refuses --test and every '
                              'test-file loader; ETT (train_forecast.py) builds no test split and evaluates the final weights on the '
                              'validation split; the run folder must be new (no best_log_0.csv). 0 = unchanged')
    snn_arg.add_argument('--test_last', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-28 (qa38): MIT-BIH full-training-file protocol (no --mitbih_val, with --test, cosine schedule): '
                              '1 = no per-epoch evaluation of the test file; every test loader is refused until the weights of the last '
                              'epoch are saved, then the one final evaluation runs. Training order, RNG and the final weights are those of '
                              '0 (every epoch starts with set_random_seed; checked against stored runs). 0 = unchanged')
    # MODI 2026-12-24 (qa35, dendrite proposal stage 2; pop LIF memd query model only; 'none' = unchanged)
    snn_arg.add_argument('--neo_dend', choices=['none', 'graded', 'lif'], default='none',
                         help='MODI 2026-12-24 (qa35): the soma-free Neocortex: every Neocortex site has 4 self-firing branches (tau 4 / 8 / '
                              '16 / 32, subtractive reset, no soma), [N, B, 4, D] streams, the layer Linear shared by the branch streams, '
                              'per-branch BN; query = BN(Linear(4D, D)(the last layer\'s 4 branch pre-reset membranes)): graded (S2) '
                              'copied to the T_h steps, lif (S2q) + a query LIF over them; none = unchanged')
    # MODI 2026-12-29 (qa40 / E42, low-rank membrane query; the pop LIF query model with --neo_readout mem only; 0 = unchanged)
    snn_arg.add_argument('--neo_qrank', type=int, default=0,
                         help='MODI 2026-12-29 (qa40): r >= 1 = the query projection of --neo_readout mem is two Linear layers D -> r -> D '
                              'without bias (nothing between them) instead of one D x D: query = LIF(BN(W_up W_down m)), m = the last '
                              'Neocortex layer soma membrane before reset; projected once per token, the LIF runs over the T_h steps; r is '
                              'used as given (never clipped to D); 0 = unchanged')
    # MODI 2026-12-11 (user requests 12-11 item 3, ideas A and B; pop LIF memd query model only; defaults = unchanged)
    snn_arg.add_argument('--neo_init', choices=['zero', 'first'], default='zero',
                         help='MODI 2026-12-11: first = every Neocortex population neuron starts its branches at its own token-0 input current')
    snn_arg.add_argument('--neo_from_hippo', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-11 (idea A): 1 = no Neocortex embedding; the Neocortex layers run on the hippocampus embedding '
                              'output, one query per hippocampus step')
    snn_arg.add_argument('--neo_kd_w', type=float, default=0.0,
                         help='MODI 2026-12-11 (idea B): weight of MSE(decoder(last-layer Neocortex spikes), hippocampus output T_h mean, '
                              'detached); 0 = off')
    snn_arg.add_argument('--neo_kd_rank', type=int, default=0, help='MODI 2026-12-11 (idea B): decoder rank (0 = embed_dim // 8)')
    snn_arg.add_argument('--neo_kd_drop', type=float, default=0.1, help='MODI 2026-12-11 (idea B): dropout on the decoder input')
    snn_arg.add_argument('--neo_kd_wd', type=float, default=1.0, help='MODI 2026-12-11 (idea B): weight decay of the decoder weights')
    snn_arg.add_argument('--neo_shuffle', action='store_true', default=False,
                         help='MODI 2026-11-02 order control: the Neocortex runs the tokens in a shuffled order and its outputs go back to the '
                              'original positions (hippocampus order unchanged)')
    snn_arg.add_argument('--neo_shuffle_fixed', type=int, default=-1,
                         help='MODI 2026-12-28 (qa37 / E39 P1; with --neo_shuffle only): k >= 0 = one fixed permutation '
                              'default_rng(k).permutation(N) for every sample, epoch and the evaluation; -1 = random per sample in training')
    snn_arg.add_argument('--head_pool', choices=['mean', 'attn', 'last'], default='mean',   # MODI 2026-11-26: + last (Sleep-EDF target epoch)
                         help='MODI 2026-11-04 (H2): token pooling in front of the classification head (attn = learned-query attention pooling)')
    snn_arg.add_argument('--fc_head', choices=['flat', 'h6', 'mean', 'lowrank'], default='flat',   # MODI 2026-12-01: + mean (order-blind head); 12-02: + lowrank (rank = --fc_head_dim)
                         help='MODI 2026-11-04 (H6, ETT): flat = Linear(N*D -> H); h6 = linear shortcut Linear(L -> H) on the normalised input '
                              '+ small head (per-token Linear(D -> fc_head_dim), then Linear(N*fc_head_dim -> H)); MODI 2026-12-01: mean = '
                              'Linear(D -> H) on the token mean of the body output (blind to the token order)')
    snn_arg.add_argument('--fc_head_dim', type=int, default=8, help='MODI 2026-11-04 (H6): per-token width d of the small head')
    snn_arg.add_argument('--res_mode', choices=['iand', 'ms'], default='iand',
                         help='MODI 2026-11-08: hippocampus residual -- iand x (1 - f(x)) (default) or ms = membrane shortcut (real-valued '
                              'stream u, u <- u + BN(W s), the block neurons fire on u)')
    snn_arg.add_argument('--neo_res', choices=['none', 'ms'], default='none',
                         help='MODI 2026-11-08: residual between Neocortex layers -- none (default) or ms = membrane shortcut')
    snn_arg.add_argument('--neo_pop', choices=['soma', 'fire'], default='soma',
                         help='MODI 2026-11-13: population neurons of the Neocortex -- soma (default: members do not fire, one soma '
                              'mixes them) or fire (no soma: the members are independent spiking neurons with time constants '
                              '--pop_taus, a unit spikes if any member does); fire needs --neo_band')
    snn_arg.add_argument('--neo_band', choices=['none', 'freq', 'same', 'rev', 'stft'], default='none',
                         help='MODI 2026-11-13: one input per member of the 4-member population Neocortex embedding -- none (default: '
                              'one shared current), freq = DCT bands, lowest band -> slowest member, rev = lowest band -> fastest '
                              'member (control), same = the unsplit signal through the 4 separate embeddings (control), stft = bin groups of a '
                              'short-time Fourier transform whose frames are the tokens (MODI 2026-11-13); needs --neo_res ms')
    snn_arg.add_argument('--token_shuffle', action='store_true', default=False,
                         help='MODI 2026-10-28 shuffle-retrain: random token order per sample in training, one fixed order in evaluation')
    snn_arg.add_argument('--neuron_scope', choices=['mixer', 'all', 'lifbase'], default='mixer',
                         help="MODI 2026-10-29 Neo-mixer: 'all' = the mixer's neuron in every neuron layer (embedding and MLP too); "
                              "'lifbase' = spikeDE LIF in the embedding and MLP")
    snn_arg.add_argument('--neo_current', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-11-21 (4-2 (가)): the Neocortex output spikes times a learned per-channel alpha are added to the input '
                              'current of the hippocampus embedding neuron (every T_h step); query form only')
    snn_arg.add_argument('--neo_current_init', type=float, default=1.0, help='MODI 2026-11-21: initial value of that alpha')
    snn_arg.add_argument('--hippo_attn', type=int, choices=[0, 1], default=1,
                         help='MODI 2026-11-21 (4-2 (나)): 0 = the hippocampus blocks have no attention sub-block (needs --neo_current 1)')
    snn_arg.add_argument('--neuron_all', choices=['sj_lif', 'lif', 'flif', 'pop_lif', 'pop_flif'], default='sj_lif',
                         help='MODI 2026-10-29 myModel: this spikeDE neuron in every hippocampus layer too (no spikingjelly LIF left)')
    snn_arg.add_argument('--pop_soma_init', type=float, default=None, help='pop_flif soma mixing weight init (None = 1/K)')
    snn_arg.add_argument('--neo_reset', choices=['spikede', 'subtract', 'zero'], default='spikede',
                         help="spikeDE neurons: spike reset at its step -- spikede (-theta*s/tau, default), subtract (theta), zero (MODI 2026-10-31)")
    snn_arg.add_argument('--mitbih_val', action='store_true', default=False,
                         help='MIT-BIH (train.py, MODI 2026-11-01): hold out fold 0 of a stratified 5-fold split of the training file as validation (80 / 20)')
    snn_arg.add_argument('--fold', type=int, default=0, help='CinC 2017: test fold 0..4 of the record-wise stratified 5-fold split')
    snn_arg.add_argument('--val_frac', type=float, default=0.1, help='share of the training part held out for validation')
    snn_arg.add_argument('--token_step', type=int, default=0,       # (--patch_stride is an older, unrelated option: dest stride)
                         help='MODI 2026-11-26: token step of myModel (0 = patch // 2 with end padding, the default; > 0 = this step, no padding)')
    snn_arg.add_argument('--token_pad', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-11-29 (patch x stride grid): with --token_step > 0, 1 = replication pad of one token step at the end '
                              '(PatchTST-style, as the default patch // 2 path); 0 = no padding (default, unchanged)')
    snn_arg.add_argument('--neo_readout', choices=['spike', 'mem', 'memd', 'memr', 'spkd'], default='spike',   # MODI 2026-12-13: + memr / spkd
                         help='MODI 2026-11-27: Neocortex output to the hippocampus queries: spikes (default) or the last layer soma membrane before reset '
                              '(mem: through q_linear -> BN -> LIF; memd: BN only, used directly as the real-valued queries)')
    snn_arg.add_argument('--neo_bidir_merge', choices=['none', 'mean', 'sum', 'bnsum', 'half', 'gate'], default='none',
                         help='MODI 2026-11-30: MUX-free bidirectional Neocortex with --neo_readout memd; merge of the forward / reverse last-layer '
                              'soma membranes into the query input (none = unidirectional, unchanged)')
    snn_arg.add_argument('--neo_tau_eps', choices=['none', 'unit', 'layer'], default='none',
                         help='MODI 2026-12-13 (user request 12-12 item 1): every Neocortex population branch time constant = --pop_taus value + '
                              'tanh(eps), eps learnable from 0 (unit: one per unit and branch; layer: one per branch per neuron); soma fixed; none = unchanged')
    snn_arg.add_argument('--neo_trep', type=int, default=0,
                         help='MODI 2026-12-13 (user request 12-12 item 7, T = N ablation): R >= 1 = every Neocortex token alone (state 0 at each '
                              'token), its input repeated R times; the last repeat\'s reset-before membrane is the query source (as the base '
                              'model); R = 1 equals --neo_memoryless; 0 = unchanged')
    snn_arg.add_argument('--token_lpad', type=int, default=0,
                         help='MODI 2026-12-13 (user request 12-12 item 6): left replication padding of the series before patching (needs '
                              '--token_step and --token_pad 1); with --patch_size W and lpad = W - P, the tokens keep the end points (and count) of '
                              'patch P at the same step, each reading the W samples that end where the patch-P token ends; 0 = unchanged')
    snn_arg.add_argument('--attn_scale_mult', type=float, default=1.0,
                         help='MODI 2026-12-13 (user request 12-12 item 6): hippocampus attention score scale dim^-0.5 times this value; 1 = unchanged')
    snn_arg.add_argument('--neo_learn_tau', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-11-30: 1 = every Neocortex neuron learns its time constants per unit (and branch; soma tau_s per unit), '
                              'tau = 1 + exp(rho), no weight decay (needs --wd_exclude_1d 1); 0 = fixed (unchanged)')
    # MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md): DH-SNN Neocortex, tau learning rate, memory+f-LIF options
    snn_arg.add_argument('--neo_dh', type=int, choices=[0, 1], default=0,
                         help='1 = the Neocortex of the pop LIF memd query model becomes official DH-SNN layers (layers.DHNeoLayer); needs --tau_lr')
    snn_arg.add_argument('--dh_tau_init', choices=['official', 'br4-32', 'taum'], default='official',
                         help='MODI 2026-12-02 (dhtau): initial time-constant range of the DH layers (layers.DH_TAU_INITS); official = unchanged')
    snn_arg.add_argument('--dh_lr', type=float, default=0.0,
                         help='MODI 2026-12-02 (dhtau): > 0 = lr of the DH layers\' synapse weights / biases (official script 1e-2); 0 = the model lr (unchanged)')
    snn_arg.add_argument('--tau_lr', type=float, default=0.0,
                         help='> 0: the time-constant parameters (learnable rho, DH tau_n / tau_m) get this lr and no weight decay; 0 = unchanged')
    snn_arg.add_argument('--neo_sel_q', type=float, default=0.5, help='sel_flif: share of past steps kept (q = 1 is f-LIF)')
    snn_arg.add_argument('--neo_sel_stat', choices=['pearson', 'cosine', 'recent', 'random'], default='pearson')
    snn_arg.add_argument('--neo_sel_axis', choices=['shared', 'unit'], default='shared')
    snn_arg.add_argument('--aux_past', choices=['none', 'rand'], default='none',
                         help='MODI 2026-11-27: accumulation aux = reconstruct the token d back (d random in 1..t) from the Neocortex output at t (weight --alpha)')
    snn_arg.add_argument('--ctx_shuffle', action='store_true', default=False,
                         help='MODI 2026-11-27 Sleep-EDF: context epochs in a random order per sample (target last), train / val / test')
    snn_arg.add_argument('--ctx_epochs', type=int, default=16,
                         help='MODI 2026-11-26 Sleep-EDF (SLEEPEDF): the target epoch and the ctx_epochs - 1 epochs before it (1..16)')
    snn_arg.add_argument('--win_s', type=float, default=30.0, help='CinC 2017 window length (s)')
    snn_arg.add_argument('--hop_s', type=float, default=15.0, help='CinC 2017 evaluation window hop (s)')
    snn_arg.add_argument('--fs_target', type=float, default=125.0, help='CinC 2017 resampling rate (Hz)')
    snn_arg.add_argument('--loss_kind', choices=['cal', 'ce'], default='cal', help='CinC 2017: CAL class-weighted CE or plain CE')
    snn_arg.add_argument('--crop_tokens', type=int, default=0, help='memory pre-check: input limited to k tokens (0 = full)')
    snn_arg.add_argument('--eval_bs', type=int, default=32)
    # MODI 2026-12-23 (qa30) -- exact linear recurrence of the pop LIF branches (neurons.PopulationFLIF.enable_linrec); default 0 = unchanged
    snn_arg.add_argument('--neo_linrec', type=int, choices=[0, 1], default=0,
                         help='MODI 2026-12-23 (qa30): 1 = every population neuron (alpha 1, pred, full history, soma lif) updates its branches '
                              'as v_{t+1} = v_t + h F_t instead of re-summing the stored increments (same model, O(N) instead of O(N^2); '
                              'equal to rounding); any other population neuron is refused; 0 = unchanged')
    # MODI 2026-12-23 (qa30) -- end
    snn_arg.add_argument('--hippo_only', action='store_true', default=False,
                         help='MODI decision 7: no neocortex; the cross-attention key/value is the hippocampus itself')
    snn_arg.add_argument('--tau', dest='tau', type=float, default=2.0)
    
    data_arg = parser.add_argument_group("data arguments")
    # data_arg.add_argument('--train_data_root', nargs='?', type=str, default='../data/5class_mitbih_train_7_187.csv', help='The root of train data root saved \n\t default: %(default)s')
    # # data_arg.add_argument('--train_data_root', nargs='?', type=str, default='./data/aami_4cls_mitbih_train_denoise_180.csv', help='The root of train data root saved \n\t default: %(default)s')
    # data_arg.add_argument('--test_data_root', nargs='?', type=str, default='../data/5class_mitbih_test_3_187.csv', help='The root of test data root saved \n\t default: %(default)s')
    # data_arg.add_argument('--sampling', dest='sampling', choices=['avg', 'min', 'cut', 'smote', 'None'], default='None')
    # data_arg.add_argument('--ratio', dest='train_val_ratio', nargs='+', type=float, default=None, help='ratio for splitting training and validation(test) dataset (default:%(default)s)')
    # data_arg.add_argument('--n_folds', dest='n_folds', type=int, default=2)
    # data_arg.add_argument('--best_folds', dest='best_folds', type=int, default=0)
    data_arg.add_argument('--num_classes', dest='num_classes', type=int, default=5)
    data_arg.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    data_arg.add_argument('--num_channels', dest='num_channels', type=int, default=1)
    data_arg.add_argument('--segment_len', dest='segment_len', type=int, default=0)
    data_arg.add_argument('--data', help='The name of dataset')
    data_arg.add_argument('--task_name', default='classification')
    data_arg.add_argument('--root_path', type=str, default='dataset',
                        help='root path of the data file')
    
    data_arg.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    data_arg.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    data_arg.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    data_arg.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    data_arg.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    data_arg.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    data_arg.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    data_arg.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    data_arg.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    data_arg.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    data_arg.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    data_arg.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    data_arg.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    data_arg.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    data_arg.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    data_arg.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    data_arg.add_argument('--extra_tag', type=str, default="", help="Anything extra")
    
    data_arg.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    config = parser.parse_args()
    
    return config


class Config():
    def __init__(self):
        self.date = time.strftime("%y%m%d", time.localtime(time.time()))
    
    def set_args(self, args:argparse.ArgumentParser):
        
        tag = ""
        if args.tag is not None:
            for t in args.tag:
                tag = tag + f"+{t}"
                
        tag_args = ["model", "keep_ratio", "patch_size", "time_num_layers", "embed_dim", "num_heads", "alpha", "mlp_ratios", "epoch", "lr", "gating"]

        for ktag in tag_args:
            vtag = getattr(args, ktag, 'na')
            tag = tag + f"+{ktag}+{vtag}"

        # review 6.1: isolate seed + variant in a SEPARATE short path level (avoids 255-byte
        # per-component filename limit) so parallel multi-seed / multi-variant runs never share
        # one best+model.pt.
        _iso = "seed{}_rec{}_tau{}_wm{}".format(
            getattr(args, 'seed', 'na'), int(bool(getattr(args, 'neo_recurrent', False))),
            getattr(args, 'neo_tau', 'na'), getattr(args, 'wrec_mode', 'full'))
        # nsmt_flif_v1: non-default conditions get their own seed+variant directory; the default name is unchanged
        if getattr(args, 'neo_neuron', 'sj_lif') != 'sj_lif':
            _iso += f"_neo{args.neo_neuron}-{args.neo_where}-a{args.neo_alpha}"
            if args.fde_step != 1.0 or args.fde_method != 'pred' or args.fde_memory != 0:
                _iso += f"-h{args.fde_step}-{args.fde_method}-m{args.fde_memory}"
        if getattr(args, 'no_neo', False):
            _iso += "_noneo"
        if getattr(args, 'hippo_only', False):
            _iso += "_hippoonly"
        if getattr(args, 'neo_bidir', False):
            _iso += "_bidir"
        if getattr(args, 'stream_rev', False):                          # MODI 2026-10-24
            _iso += "_srev"
        if getattr(args, 'neo_stream_fuse', 'none') != 'none':
            _iso += f"_sf{args.neo_stream_fuse}"
        if getattr(args, 'model', 'myModel') == 'streamMixer':        # MODI 2026-10-21 (popk)
            _iso += f"_smix-{args.mixer}-K{len(str(args.pop_taus).split(','))}-L{args.num_layers}-a{args.neo_alpha}"
        if getattr(args, 'model', 'myModel') == 'neoMixer':
            _iso += f"_mix-{args.mixer}" + ("-bidir" if getattr(args, 'mixer_bidir', False) else "") + f"-L{args.num_layers}-a{args.neo_alpha}"
        if (getattr(args, 'neo_neuron', 'sj_lif') in ('pop_flif', 'pop_lif') or getattr(args, 'mixer', '') == 'pop_flif') and getattr(args, 'pop_taus', '4,8,16,32') != '4,8,16,32':   # pop_lif: MODI 2026-11-13
            _iso += "_pt" + args.pop_taus.replace(',', '-')
        # stage 9 suffixes (absent for every earlier configuration)
        if getattr(args, 'hippo_ssa', False):
            _iso += f"_ssaT{args.hippo_T}"
        if getattr(args, 'hippo_xattn', False):
            _iso += f"_xaT{args.hippo_T}"
        if getattr(args, 'pos_emb', False):
            _iso += "_pe"
        if int(getattr(args, 'ssa_pe', 1)) == 0:
            _iso += "_nope"
        if getattr(args, 'mixer_comb', 'or') != 'or':                    # MODI 2026-10-21 (BiX)
            _iso += {'xattn': '_xa', 'xattn_ch': '_xach', 'lin': '_lin', 'linmem': '_linmem', 'linmx': '_linmx',
                     'xattnmem': '_xamem', 'linxor': '_linxor'}[args.mixer_comb]   # MODI 2026-10-23 / 24: membrane fusion, spike xor
        if getattr(args, 'attn_bn', False):
            _iso += "_abn"
        if getattr(args, 'attn_score', 'dot') != 'dot':                  # MODI 2026-11-18
            _iso += "_axl"
        if getattr(args, 'hippo_xattn_mode', 'replace') != 'replace':      # MODI 2026-10-26 (B)
            _iso += f"_xa{args.hippo_xattn_mode}"
        if float(getattr(args, 'neo_grad', 0.5)) != 0.5:
            _iso += f"_ng{float(args.neo_grad):g}"
        if getattr(args, 'neo_memoryless', False):
            _iso += "_nomem"
        if int(getattr(args, 'neo_query_u0', 0) or 0):                     # MODI 2026-12-10 (condition U)
            _iso += "_nqu"
        if int(getattr(args, 'neo_late_fuse', 0) or 0):                    # MODI 2026-12-15 (late additive fusion)
            _iso += "_nlf"
        if int(getattr(args, 'neo_qpos', 0) or 0):                         # MODI 2026-12-15 (position-only control)
            _iso += "_nqpos"
        if (getattr(args, 'neo_mtq', 'none') or 'none') != 'none':          # MODI 2026-12-21 (multi-timescale query MQ-m / MQ-s)
            _iso += {'member': '_mtqm', 'soma': '_mtqs'}[args.neo_mtq]
        if int(getattr(args, 'neo_mcal', 0) or 0):                          # MODI 2026-12-23 (qa27 M_cal)
            _iso += "_ncal"
        if int(getattr(args, 'neo_key_neo', 0) or 0):                      # MODI 2026-12-23 (qa29 X1, QKs: keys from the Neocortex)
            _iso += "_nkey"
        if (getattr(args, 'neo_qform', 'none') or 'none') != 'none':        # MODI 2026-12-23 (qa31 Q0 / Q1 / Q2 query readout)
            _iso += {'soma_proj': '_nqf0', 'branch_proj': '_nqf1', 'branch_proj_lif': '_nqf2'}[args.neo_qform]
        if int(getattr(args, 'neo_qrank', 0) or 0):                         # MODI 2026-12-29 (qa40 low-rank membrane query)
            _iso += f"_nqr{int(args.neo_qrank)}"
        if (getattr(args, 'neo_key_mem', 'none') or 'none') != 'none':      # MODI 2026-12-24 (qa32 K_m / K_ms: keys from the membrane)
            _iso += {'graded': '_nkm', 'lif': '_nkms'}[args.neo_key_mem]
        if int(getattr(args, 'attn_causal', 0) or 0):                       # MODI 2026-12-24 (qa33 causal attention mask)
            _iso += "_cz"
        if (getattr(args, 'neo_dend', 'none') or 'none') != 'none':        # MODI 2026-12-24 (qa35 S2 / S2q: soma-free Neocortex)
            _iso += {'graded': '_ndg', 'lif': '_ndl'}[args.neo_dend]
        if getattr(args, 'neo_init', 'zero') != 'zero':                     # MODI 2026-12-11 (first-token fill)
            _iso += f"_ni{args.neo_init}"
        if int(getattr(args, 'neo_from_hippo', 0) or 0):                    # MODI 2026-12-11 (idea A)
            _iso += "_nfh"
        if float(getattr(args, 'neo_kd_w', 0.) or 0.) > 0:                  # MODI 2026-12-11 (idea B)
            _iso += f"_kd{args.neo_kd_w:g}-r{args.neo_kd_rank}-d{args.neo_kd_drop:g}-wd{args.neo_kd_wd:g}"
        if getattr(args, 'token_shuffle', False):                         # MODI 2026-10-28
            _iso += "_tshuf"
        if getattr(args, 'neo_shuffle', False):                           # MODI 2026-11-02
            _iso += "_nshuf"
            if int(getattr(args, 'neo_shuffle_fixed', -1)) >= 0:          # MODI 2026-12-28 (qa37)
                _iso += f"_nsfx{int(args.neo_shuffle_fixed)}"
        if int(getattr(args, 'neo_trep', 0) or 0):                          # MODI 2026-12-13 (item 7, T = N ablation)
            _iso += f"_ntrep{int(args.neo_trep)}"
        if int(getattr(args, 'token_lpad', 0) or 0):                        # MODI 2026-12-13 (item 6)
            _iso += f"_lpad{int(args.token_lpad)}"
        if float(getattr(args, 'attn_scale_mult', 1.0) or 1.0) != 1.0:          # MODI 2026-12-13 (item 6)
            _iso += f"_asm{float(args.attn_scale_mult):g}"
        if getattr(args, 'head_pool', 'mean') != 'mean':                  # MODI 2026-11-04 (H2)
            _iso += f"_hp{args.head_pool}"
        if getattr(args, 'fc_head', 'flat') == 'mean':                    # MODI 2026-12-01 (order-blind head; fc_head_dim unused)
            _iso += "_fhmean"
        elif getattr(args, 'fc_head', 'flat') != 'flat':                  # MODI 2026-11-04 (H6)
            _iso += f"_fh{args.fc_head}d{args.fc_head_dim}"
        if getattr(args, 'res_mode', 'iand') != 'iand':                   # MODI 2026-11-08 (membrane shortcut)
            _iso += f"_res{args.res_mode}"
        if getattr(args, 'neo_res', 'none') != 'none':
            _iso += f"_nres{args.neo_res}"
        if getattr(args, 'neo_band', 'none') != 'none':                   # MODI 2026-11-13 (frequency bands)
            _iso += f"_band{args.neo_band}"
        if getattr(args, 'neo_pop', 'soma') != 'soma':                    # MODI 2026-11-13 (STFT test)
            _iso += f"_pop{args.neo_pop}"
        if getattr(args, 'neuron_scope', 'mixer') != 'mixer':             # MODI 2026-10-29
            _iso += {'all': '_nall', 'lifbase': '_nlb'}[args.neuron_scope]
        if getattr(args, 'neuron_all', 'sj_lif') != 'sj_lif':             # MODI 2026-10-29 (myModel)
            _iso += f"_na{args.neuron_all.replace('_', '')}"
        if getattr(args, 'pop_soma_init', None) is not None:
            _iso += f"_psi{args.pop_soma_init:g}"
        if getattr(args, 'neo_reset', 'spikede') != 'spikede':             # MODI 2026-10-31
            _iso += f"_rst{args.neo_reset}"
        if getattr(args, 'mitbih_val', False):                            # MODI 2026-11-01
            _iso += "_mbval"
        if getattr(args, 'neo_readout', 'spike') != 'spike':              # MODI 2026-11-27
            _iso += f"_nro{args.neo_readout}"
        if getattr(args, 'aux_past', 'none') != 'none':
            _iso += f"_ap{args.aux_past}"
        if getattr(args, 'neo_bidir_merge', 'none') != 'none':             # MODI 2026-11-30
            _iso += f"_bd{args.neo_bidir_merge}"
        if int(getattr(args, 'neo_learn_tau', 0) or 0):                     # MODI 2026-11-30
            _iso += "_ltau"
        if getattr(args, 'neo_tau_eps', 'none') not in (None, 'none'):       # MODI 2026-12-13 (item 1)
            _iso += f"_teps{args.neo_tau_eps}"
        if int(getattr(args, 'neo_dh', 0) or 0):                            # MODI 2026-12-02 (neuron swap)
            _iso += "_dh"
        if float(getattr(args, 'tau_lr', 0.) or 0.) > 0:
            _iso += f"_tlr{args.tau_lr}"
        if (getattr(args, 'dh_tau_init', 'official') or 'official') != 'official':   # MODI 2026-12-02 (dhtau)
            _iso += f"_dti{args.dh_tau_init}"
        if float(getattr(args, 'dh_lr', 0.) or 0.) > 0:
            _iso += f"_dlr{args.dh_lr}"
        if getattr(args, 'neo_neuron', 'sj_lif') == 'sel_flif':
            _iso += f"_sq{args.neo_sel_q}-{args.neo_sel_stat}-{args.neo_sel_axis}"
        if int(getattr(args, 'token_step', 0) or 0) > 0:                   # MODI 2026-11-26
            _iso += f"_ts{args.token_step}"
        if int(getattr(args, 'token_pad', 0) or 0):                        # MODI 2026-11-29 (patch x stride grid)
            _iso += "_tp"
        if int(getattr(args, 'neo_linrec', 0) or 0):                       # MODI 2026-12-23 (qa30): linear recurrence (off: unchanged)
            _iso += "_nlr"
        if (getattr(args, 'rr_mode', 'none') or 'none') != 'none':            # MODI 2026-12-27 (qa36): repeated retrieval (off: unchanged)
            _iso += f"_rr{args.rr_mode}{int(args.rr_r)}a{float(args.rr_alpha):g}"
        if str(getattr(args, 'data', '')).upper() == 'SLEEPEDF':           # MODI 2026-11-26 (Sleep-EDF, (나))
            _iso += f"_f{args.fold}_ctx{args.ctx_epochs}" + ("_cshuf" if getattr(args, 'ctx_shuffle', False) else "")
        if str(getattr(args, 'data', '')).upper() in ('CINC2017', 'SHD'):
            _iso += f"_f{args.fold}" + ("_ce" if getattr(args, 'loss_kind', 'cal') == 'ce' and str(args.data).upper() == 'CINC2017' else '')
            if getattr(args, 'crop_tokens', 0):
                _iso += f"_crop{args.crop_tokens}"
        if int(getattr(args, 'neo_current', 0)):                          # MODI 2026-11-21 (4-2 coupling placement)
            _iso += "_nc" + ("" if float(getattr(args, 'neo_current_init', 1.0)) == 1.0 else f"{float(args.neo_current_init):g}")
        if not int(getattr(args, 'hippo_attn', 1)):
            _iso += "_noattn"
        if int(getattr(args, 'wd_exclude_1d', 0)):                         # MODI 2026-11-20 (hyperparameter range 1)
            _iso += "_wdx"
        if getattr(args, 'head_wd', None) is not None:                     # MODI 2026-12-05 (head weight decay)
            _iso += f"_hwd{float(args.head_wd):g}"
        if float(getattr(args, 'cls_head_dropout', 0.0) or 0.0) != 0.0:    # MODI 2026-12-10 (MIT-BIH recipe)
            _iso += f"_hdo{float(args.cls_head_dropout):g}"
        if int(getattr(args, 'val_per_epoch', 1)) != 1:
            _iso += f"_vpe{int(args.val_per_epoch)}"
        if float(getattr(args, 'lr_warmup', -1.0)) >= 0:                  # MODI 2026-11-23 (hyperparameter range 2)
            _iso += f"_wu{float(args.lr_warmup):g}"
        if int(getattr(args, 'aux_shift', 0)) != 0:                       # MODI 2026-11-20 (aux-target memory check): always last
            _iso += f"_auxs{int(args.aux_shift)}"
        self.save_result_path = os.path.join(os.getcwd(), args.log_dir, self.date, self.date + tag, _iso)
        
        self.save_log_path = os.path.join(self.save_result_path, 'log')
        os.makedirs(self.save_log_path, exist_ok=True)
        
        self.device = torch.device(f'cuda:{args.num_device}' if torch.cuda.is_available() else 'cpu')
        
        for karg, varg in args._get_kwargs():
            setattr(self, f"{karg}", varg)

        if self.best_save: 
            self.save_model_state_path = os.path.join(self.save_result_path, "model_state")
            os.makedirs(self.save_model_state_path, exist_ok=True) 
            
        if self.config : delattr(self, "config")
        delattr(self, "num_device")
        delattr(self, "log_dir")
        delattr(self, "tag")
        
    def load_args(self, config_path:str, config:argparse.ArgumentParser):
        
        args_info_path = os.path.join(config_path, "model_state", "config.pt")
        args = torch.load(args_info_path, map_location='cpu')
        
        for kargs, vargs in args.items():
            if hasattr(config, kargs) and kargs in ['test', 'only_path_test']:
                setattr(self, f"{kargs}", getattr(config, kargs))
            else:
                setattr(self, f"{kargs}", vargs)
                
        self.saved_epoch = config.saved_epoch if self.saved_epoch.__len__() < 3 else self.saved_epoch
            
        self.save_result_path = config_path
        self.save_log_path = os.path.join(self.save_result_path, 'log')
        self.device = torch.device(f'cuda:{config.num_device}' if torch.cuda.is_available() else 'cpu')
        self.save_model_state_path = os.path.join(self.save_result_path, "model_state")
    
    def save_arg(self):
        
        """call only in training phase
        """
        
        args = {key:value for key, value in self.__dict__.items() if not key.startswith('__') and not callable(key)}
        
        torch.save(args, self.save_model_state_path + "/config.pt")

    def print_info(self):

        args = {key:value for key, value in self.__dict__.items() if not key.startswith('__') and not callable(key)}
        
        print(f"{' PARAMETERS INFO ':=^100s}")

        with open(self.save_log_path + 'args.txt', 'w', encoding='utf-8') as args_txt:
            for k, v in args.items():
                arg = f"{k:-<30s}{str(v):->70s}"
                print(arg)
                args_txt.write(str(arg) + '\n')
                
            print('\n')
    