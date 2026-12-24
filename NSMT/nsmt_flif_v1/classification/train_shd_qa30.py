"""MODI 2026-12-23 (qa30, part 2): SHD external mechanism test of the pop LIF memd query model F and its controls (Codex AX 3.5,
AW2 3.3). New entry; train_rhythm.py (stage 9) is untouched and its numbers are NOT this model's.

Data   dataset/shd/shd_bin10ms_1s.npz (shd_convert.py: 700 channels, the first 1 s in 10 ms bins = 100 bins, uint8 spike counts, shorter
       samples zero-padded; 0.02 % of the training spikes lie after 1 s and are dropped). One token = one bin (patch 1, step 1, no
       padding): 100 tokens of 700 counts.
Split  validation = every official-training sample of speaker 9 (827, all 20 classes; the speaker whose count is closest to 10 % of the
       8,156, chosen from the training metadata only); training = the other 7,329 (speakers 0 1 2 3 6 7 8 10 11); test = the official
       2,264. Fixed for every seed and condition (no RNG). Reported subsets of the test (speaker_result.csv): unseen speakers 4 / 5
       (1,840), training speakers (381), the validation speaker 9 (43).
Model  the classification myModel (load_model.LOAD_MODEL, so --neo_linrec 1 switches the exact linear recurrence of the population
       branches on, neurons.enable_linrec). Training forward with train_mode 'testing' and model.train(): the same logits and
       gradients as 'training' with --alpha 0 (plain CE, train_rhythm.py), without running the unused reconstruction decoder.
Loop   AdamW (utils.make_adamw, --wd_exclude_1d), timm cosine (framework get_scheduler), plain CE, the RNG seeded once; epoch e shuffles
       with seed * 1000 + e (rhythm_data.loader). Selection: the highest validation accuracy, ties to the earlier epoch; those weights
       (model_state/checkpoint.pth) are tested once (log/final+result.csv, rhythm_eval.final_test: accuracy, macro-F1, syops, neuron
       energy); model_state/best+model.pt = the last epoch (not tested).
Diag   log/diag.csv: before training (epoch -1) and after every epoch, on the first 256 validation samples: firing rate of every
       spiking neuron module, the silent-unit share of each Neocortex population neuron, the mean per-token query norm (q_bn output
       of the direct-query attention), and the epoch's mean gradient norms (Neocortex / hippocampus / head).
Aux    log/attn_ops.csv (report only, BD P2-7): additions in q k^T and A v per test sample (syops does not count them), x 0.9 pJ.
Checks (fail-closed, after Codex plan audit BD): the condition comes from --tag <cond>_pe<ssa_pe> and the built model must be that
       condition (check_model: switches, mean pooling, IAND, the attention's relative bias, the query path, tau / reset / step of every
       neuron, the linear recurrence on every population neuron, the initial soma weights and position table, options that must be
       off); a non-finite loss or gradient norm stops before opt.step(); validation and test probabilities are checked ([n, 20],
       finite, rows sum to 1, the split's units and labels) before any argmax; diag.csv may miss only the named values. The
       registered re-evaluation of a finished run is load_selected(run_dir) (checkpoint.pth, not best+model.pt).
usage: see scripts/run_shd_qa30.sh
"""
import csv
import hashlib
import io
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from config import Config, parse_arguments, set_random_seed  # noqa: E402
from load_model import LOAD_MODEL  # noqa: E402
from utils import EpochLog, get_scheduler, make_adamw  # noqa: E402
from neurons import PopulationFLIF, LIFNeuron, DendriteLIF  # noqa: E402   (qa35: + DendriteLIF)
import rhythm_data as rd  # noqa: E402
import rhythm_eval as re_  # noqa: E402

SHD_NPZ = rd.SHD_NPZ
VAL_SPK = 9
TRAIN_SPK = (0, 1, 2, 3, 6, 7, 8, 9, 10, 11)
SIZES = dict(train=7329, val=827, test=2264, unseen45=1840, seen_train=381, val_spk=43)
NEO = ('encoding_neo', 'time_block')
DIAG_N = 256


def stop(msg):
    raise SystemExit(f'STOP (qa30 shd): {msg}')


def shd_data():
    d = np.load(SHD_NPZ)
    xtr, ytr, str_ = d['x_train'], d['y_train'], d['spk_train']
    xte, yte, ste = d['x_test'], d['y_test'], d['spk_test']
    if xtr.shape != (8156, 100, 700) or xte.shape != (2264, 100, 700) or sorted(set(str_.tolist())) != list(TRAIN_SPK):
        stop(f'unexpected SHD arrays {xtr.shape} {xte.shape} {sorted(set(str_.tolist()))}')
    va = np.where(str_ == VAL_SPK)[0]
    tr = np.where(str_ != VAL_SPK)[0]
    te = np.arange(len(yte))
    sub = dict(unseen45=np.isin(ste, (4, 5)), seen_train=~np.isin(ste, (4, 5, VAL_SPK)), val_spk=ste == VAL_SPK)
    got = dict(train=len(tr), val=len(va), test=len(te), **{k: int(v.sum()) for k, v in sub.items()})
    if got != SIZES or len(np.unique(ytr[va])) != 20 or len(np.unique(ytr[tr])) != 20:
        stop(f'split sizes {got} != {SIZES} or a class is missing')
    if sorted(set(yte.tolist())) != list(range(20)) or sorted(set(ytr.tolist())) != list(range(20)):
        stop('labels are not 0 .. 19')
    return dict(train=rd.ShdSet(xtr, ytr, tr), val=rd.ShdSet(xtr, ytr, va, with_index=True), test=rd.ShdSet(xte, yte, te, with_index=True),
                spk_test=ste, sub=sub, sizes=got, counts=np.bincount(ytr[tr], minlength=20), ytr=ytr, yte=yte)


CONDS = ('F', 'M', 'S', 'P', 'L', 'D', 'Q0', 'Q1', 'Q2', 'Km', 'Kms', 'S2', 'S2q')   # MODI 2026-12-23 (qa31): + Q0 / Q1 / Q2 (--neo_qform);
QFORM = {'Q0': 'soma_proj', 'Q1': 'branch_proj', 'Q2': 'branch_proj_lif'}   # the query readout; every other condition 'none'
KMEM = {'Km': 'graded', 'Kms': 'lif'}   # MODI 2026-12-24 (qa32): + Km / Kms (--neo_key_mem, keys from the membrane); others 'none'
DEND = {'S2': 'graded', 'S2q': 'lif'}   # MODI 2026-12-24 (qa35): + S2 / S2q (--neo_dend, the soma-free Neocortex); others 'none'
QFORM_SSA = {'S2': 'dend_proj', 'S2q': 'dend_proj_lif'}   # qa35: the attention's q_form of S2 / S2q (model.neo_qform stays 'none')
# registered switches per condition (BD P2-5): memoryless, shuffle, qpos, late fusion
SWITCH = {'F': (False, False, False, False), 'M': (True, False, False, False), 'S': (False, True, False, False),
          'P': (True, False, True, False), 'L': (False, False, False, True), 'D': (False, False, False, False),
          'Q0': (False, False, False, False), 'Q1': (False, False, False, False), 'Q2': (False, False, False, False),
          'Km': (False, False, False, False), 'Kms': (False, False, False, False),
          'S2': (False, False, False, False), 'S2q': (False, False, False, False)}   # qa35


def check_model(args, model, cond, built=True):
    """the built model is the registered condition `cond` (fail-closed; BD P2-5). built=True: also the initial values that training
    changes (the soma mixing weights 0.5, the position table 0)."""
    if cond not in CONDS:
        stop(f'unknown condition {cond}')
    # MODI 2026-12-24 (qa33 / E35): T_h = --hippo_T, 4 (registered default) or 1 / 2 for F and D only; the causal attention mask
    # (--attn_causal 1, every block's attn_window = -1) for F and D only, without the relative bias; neither otherwise
    th, cz = int(args.hippo_T), int(getattr(args, 'attn_causal', 0) or 0)
    if th not in (1, 2, 4) or (th != 4 and cond not in ('F', 'D')):
        stop(f'{cond}: --hippo_T {th} (4; 1 / 2 for F and D only)')
    if cz not in (0, 1) or (cz and (cond not in ('F', 'D') or int(args.ssa_pe) != 0 or th != 4)):
        stop(f'{cond}: --attn_causal {cz} (1 for F and D only, with --ssa_pe 0 and --hippo_T 4)')
    if int(getattr(model, 'attn_causal', 0) or 0) != cz or any(int(getattr(blk.ssa, 'attn_window', 0) or 0) != (-1 if cz else 0)
                                                             for blk in model.data_block):
        stop(f'{cond}: attention band (attn_window) is not {-1 if cz else 0} in every block')
    if int(model.num_patches) != 100 or int(model.tok_dim) != 700 or int(model.T_h) != th or int(model.patch_size) != 1 or int(model.stride) != 1:
        stop(f'tokens {model.num_patches} tok_dim {model.tok_dim} T_h {model.T_h} (want {th}) patch {model.patch_size} stride {model.stride}')
    if not isinstance(model.padding_patch_layer, nn.Identity) or bool(model.pos_emb) or getattr(model, 'roll_mode', 'none') != 'none':
        stop('padding / absolute hippocampus position / roll present')
    if bool(model.ssa_pe) != bool(int(args.ssa_pe)):
        stop('relative position bias setting differs from --ssa_pe')
    if model.head_pool != 'mean' or getattr(model, 'res_mode', 'iand') != 'iand' or model.token_shuffle is not None:
        stop(f'head_pool {model.head_pool} (want mean), res_mode {getattr(model, "res_mode", None)} (want iand), token_shuffle')
    off = dict(no_neo=model.no_neo, hippo_only=model.hippo_only, neo_bidir=model.neo_bidir, neo_streams=model.neo_streams,
               neo_learn_tau=model.neo_learn_tau, neo_query_u0=model.neo_query_u0, neo_from_hippo=model.neo_from_hippo,
               neo_kd=model.neo_kd_w != 0, neo_trep=model.neo_trep != 0, neo_tau_eps=model.neo_tau_eps != 'none',
               neo_init=model.neo_init != 'zero', neo_band=model.neo_band != 'none', neo_current=bool(model.neo_current),
               aux_past=model.aux_past != 'none', attn_scale=float(getattr(model, 'attn_scale_mult', 1.0)) != 1.0,
               prefix=bool(getattr(model, 'prefix_tokens', 0)), neo_dh=bool(getattr(model, 'neo_dh', False)),
               neo_mtq=(getattr(model, 'neo_mtq', 'none') or 'none') != 'none',   # 12-21 multi-timescale query
               neo_key_neo=bool(getattr(model, 'neo_key_neo', False)))           # qa29 QKs (absent before that merge)
    if any(off.values()):
        stop(f'options that must be off: {[k for k, v in off.items() if v]}')
    got = (bool(model.neo_memoryless), model.neo_shuffle is not None, bool(getattr(model, 'neo_qpos', False)),
           bool(getattr(model, 'neo_late_fuse', False)))
    if got != SWITCH[cond]:
        stop(f'{cond}: memoryless / shuffle / qpos / late fusion = {got} (want {SWITCH[cond]})')
    dd = DEND.get(cond, 'none')                                       # MODI 2026-12-24 (qa35): the soma-free Neocortex of S2 / S2q
    if (getattr(model, 'neo_dend', 'none') or 'none') != dd:
        stop(f'{cond}: neo_dend is not {dd}')
    qf = QFORM.get(cond, 'none')                                      # MODI 2026-12-23 (qa31): the query readout of the condition
    qfs = QFORM_SSA.get(cond, qf)                                     # MODI 2026-12-24 (qa35): S2 / S2q set the attention's q_form only
    if (getattr(model, 'neo_qform', 'none') or 'none') != qf or any((getattr(a, 'q_form', 'none') or 'none') != qfs
                                                                   for blk in model.data_block for a in [getattr(blk, 'ssa', None)] if a is not None):
        stop(f'{cond}: query readout (neo_qform / q_form) is not {qf} / {qfs}')
    km = KMEM.get(cond, 'none')                                      # MODI 2026-12-24 (qa32): the key source of the condition
    if (getattr(model, 'neo_key_mem', 'none') or 'none') != km or any((getattr(a, 'k_mem', 'none') or 'none') != km
                                                                     for blk in model.data_block for a in [getattr(blk, 'ssa', None)] if a is not None):
        stop(f'{cond}: key source (neo_key_mem / k_mem) is not {km}')
    ssas = [blk.ssa for blk in model.data_block]
    if len(ssas) != 1 or any(bool(a.pe) != bool(int(args.ssa_pe)) or a.score != 'dot' or a.kv_cat for a in ssas):
        stop('one block; its attention: relative bias = --ssa_pe, dot score, no kv_cat')
    if km != 'none':                                                 # MODI 2026-12-24 (qa32, Codex BQ P2-5): the registered values
        if (int(args.ssa_pe) != 0 or float(args.pop_soma_init) != 0.5 or int(args.hippo_T) != 4 or int(args.time_num_layers) != 2
                or int(args.embed_dim) != 128 or int(args.num_heads) != 8 or int(getattr(args, 'neo_linrec', 0) or 0) != 1):
            stop(f'{cond}: the registered SHD setting (ssa_pe 0, pop_soma_init 0.5, hippo_T 4, time_num_layers 2, D 128, 8 heads, linrec 1)')
        if not all(isinstance(a.k_linear, nn.Linear) and isinstance(a.k_bn, nn.BatchNorm1d) and type(a.k_lif.neuron) is LIFNeuron
                   and a.q_linear is None and a.q_lif is None for a in ssas):
            stop(f'{cond}: key modules (k_linear Linear, k_bn BatchNorm1d, k_lif spikeDE LIF) and the direct query (no q_linear / q_lif)')
    pops = [m for m in model.modules() if isinstance(m, PopulationFLIF)]
    hips = [m for m in model.modules() if type(m) is LIFNeuron]
    dends = [m for m in model.modules() if isinstance(m, DendriteLIF)]   # MODI 2026-12-24 (qa35)
    if bool(dends) != (dd != 'none'):
        stop(f'{cond}: {len(dends)} soma-free branch neurons (want 3 for S2 / S2q only)')
    if dd != 'none':                                                  # MODI 2026-12-24 (qa35): S2 / S2q, the registered structure
        D = int(args.embed_dim)
        if (int(args.ssa_pe) != 0 or float(args.pop_soma_init) != 0.5 or int(args.hippo_T) != 4 or int(args.time_num_layers) != 2
                or D != 128 or int(args.num_heads) != 8 or int(getattr(args, 'neo_linrec', 0) or 0) != 0):
            stop(f'{cond}: the registered SHD setting (ssa_pe 0, pop_soma_init 0.5, hippo_T 4, time_num_layers 2, D 128, 8 heads, linrec 0)')
        mem = list(model.time_block.Mem)
        sites = [model.encoding_neo.emb_lif] + [lay.lif for lay in mem]
        if (pops or len(dends) != 3 or len(mem) != 2 or sorted(map(id, sites)) != sorted(map(id, dends))
                or any(tuple(x.tau.tolist()) != (4., 8., 16., 32.) or x.threshold != 1.0 or x.surrogate_scale != 5.0
                       or x.reset_mode != 'subtract' or x.size != D or list(x.parameters()) for x in dends)):
            stop(f'{cond}: three DendriteLIF sites (embedding, 2 layers), tau 4 / 8 / 16 / 32, threshold 1, arctan 5, subtract, no '
                 f'population neuron')
        if any(not (type(lay.bn) is nn.BatchNorm1d and lay.bn.num_features == 4 * D) or not isinstance(lay.w_in, nn.Linear)
               or tuple(lay.w_in.weight.shape) != (D, D) for lay in mem):
            stop(f'{cond}: layer BN BatchNorm1d(4D) and w_in Linear(D, D)')
        if len(hips) != (8 if cond == 'S2q' else 7) or not model.hippo_xattn or model.hippo_ssa or model.hippo_xattn_mode != 'query' \
                or model.neo_readout != 'memd' or model.neo_res != 'ms' or model.neo_grad != 1.0:
            stop(f'{cond}: hippo_xattn query, memd readout, neo_res ms, neo_grad 1, {8 if cond == "S2q" else 7} spikeDE LIF')
        for a in ssas:
            lin, ql = a.q_linear, a.q_lif
            if not (isinstance(lin, nn.Linear) and lin.bias is None and lin.out_features == D and lin.in_features == 4 * D):
                stop(f'{cond}: query Linear {lin} (want Linear({4 * D}, {D}), no bias)')
            if (ql is None) != (cond != 'S2q') or (ql is not None and (type(ql) is not type(a.k_lif) or type(ql.neuron) is not LIFNeuron)):
                stop(f'{cond}: query LIF {type(ql).__name__} (want a copy of k_lif for S2q only)')
            if not a.q_direct or bool(getattr(a, 'late_fuse', False)):
                stop(f'{cond}: direct membrane query, no late fusion')
        if any(hasattr(x, 'linrec') for x in dends):
            stop(f'{cond}: linear recurrence on a firing branch')
    if any(float(h.tau.reshape(-1)[0]) != 2.0 or h.reset_mode != 'spikede' or h.step != 1.0 or h.threshold != 1.0 for h in hips):
        stop('spikeDE LIF: tau 2, reset spikede, step 1, threshold 1')
    if dd != 'none':                                                  # qa35: checked above
        pass
    elif cond == 'D':                                                 # Spikformer(DE)
        if not model.hippo_ssa or model.hippo_xattn or pops or int(getattr(args, 'neo_linrec', 0) or 0) or len(hips) != 8:
            stop('D: hippo_ssa, no cross-attention, no population neuron, no --neo_linrec, 8 spikeDE LIF')
    else:
        if model.hippo_ssa or not (model.hippo_xattn and model.hippo_xattn_mode == 'query' and model.neo_readout == 'memd'
                                   and model.neo_res == 'ms' and model.neo_grad == 1.0 and len(pops) == 3
                                   and len(hips) == (8 if cond == 'Q2' else 7)):   # qa31: Q2 adds the query LIF
            stop('F family: hippo_xattn query, memd readout, neo_res ms, neo_grad 1, three population neurons, 7 spikeDE LIF (Q2: 8)')
        if qf != 'none':                                              # MODI 2026-12-23 (qa31): W0 / W1 shape, no bias, the query LIF
            D = int(args.embed_dim)
            for a in ssas:
                lin, ql = a.q_linear, a.q_lif
                if not (isinstance(lin, nn.Linear) and lin.bias is None and lin.out_features == D
                        and lin.in_features == (D if qf == 'soma_proj' else 4 * D)):
                    stop(f'{cond}: query Linear {lin} (want Linear({D if qf == "soma_proj" else 4 * D}, {D}), no bias)')
                if (ql is None) != (qf != 'branch_proj_lif') or (ql is not None and (type(ql) is not type(a.k_lif)
                                                                                     or type(ql.neuron) is not LIFNeuron)):
                    stop(f'{cond}: query LIF {type(ql).__name__} (want a copy of k_lif for Q2 only)')
        if not all(a.q_direct and bool(getattr(a, 'late_fuse', False)) == (cond == 'L') for a in ssas):
            stop('F family: direct membrane query; late fusion exactly for L')
        if not all(p.alpha == 1.0 and p.memory is None and p.has_soma and tuple(p.tau.tolist()) == (4., 8., 16., 32.) and p.step == 1.0
                   and p.threshold == 1.0 and p.reset_mode == 'spikede' and p.method == 'pred' and not getattr(p, 'init_first', False)
                   and p.soma.tau_s == 2.0 and p.soma.reset_mode == 'subtract' for p in pops):
            stop('population neurons: alpha 1, pred, full history, tau 4 / 8 / 16 / 32, step 1, reset spikede, soma tau_s 2 subtract')
        if built and not all(bool((p.soma.weight == float(args.pop_soma_init)).all()) for p in pops):
            stop('soma mixing weights do not start at --pop_soma_init')
        lin = [bool(getattr(p, 'linrec', False)) for p in pops]
        if not all(lin) or not int(getattr(args, 'neo_linrec', 0) or 0):
            stop(f'F family runs with --neo_linrec 1 (got {lin})')
        if cond == 'P':
            t = model.neo_qpos_table
            if tuple(t.shape) != (100, 1, 1, int(args.embed_dim)) or (built and bool(t.detach().abs().sum() != 0)):
                stop('P: position table [100, 1, 1, D], zero at the start')
    if not hips:
        stop('no spikeDE LIF in the hippocampus (--neuron_all lif)')


@torch.no_grad()
def perm_gap(model, x, perm):
    """max |logits(x) - logits(x with the frames permuted)| / (1 + max |logits|), eval mode (BD P2-5: M and D see no frame order)."""
    model.eval(); model.train_mode = 'testing'
    z0 = re_._logits(model, x); functional.reset_net(model)
    z1 = re_._logits(model, x[..., perm]); functional.reset_net(model)
    return float((z1 - z0).abs().max() / (1. + z0.abs().max()))


def grad_norms(model):
    s = {'neo': 0., 'hippo': 0., 'head': 0.}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        k = 'head' if n.startswith('head.') else ('neo' if n.startswith(NEO) else 'hippo')
        s[k] += float(p.grad.detach().double().pow(2).sum())
    return {k: math.sqrt(v) for k, v in s.items()}


def train_epoch(model, dl, criterion, opt, device):
    model.train(); model.train_mode = 'testing'                      # decoder not run; BN / dropout in training mode
    tot = 0.; n = 0; gsum = {'neo': 0., 'hippo': 0., 'head': 0.}
    for x, y in dl:
        x = x.float().to(device); y = y.long().to(device)
        out = model(x)
        z = out[0] if isinstance(out, tuple) else out
        loss = criterion(z, y)
        if not math.isfinite(loss.item()):                            # BD P1-4: before backward / step
            stop('non-finite training loss')
        opt.zero_grad(); loss.backward()
        gn = grad_norms(model)
        if not all(math.isfinite(v) for v in gn.values()):
            stop(f'non-finite gradient norm {gn}')
        for k, v in gn.items():
            gsum[k] += v
        opt.step()
        functional.reset_net(model)
        tot += loss.item(); n += 1
    return {'loss': tot / n, 'ce': tot / n}, {k: v / n for k, v in gsum.items()}


@torch.no_grad()
def diag(model, ds, device, gnorm=None):
    """firing per spiking module, silent units of each Neocortex population neuron, query norm, on the first DIAG_N validation samples."""
    model.eval(); model.train_mode = 'testing'
    rec, hs = {}, []
    for name, m in model.named_modules():
        if isinstance(m, (PopulationFLIF, LIFNeuron, DendriteLIF)):   # MODI 2026-12-24 (qa35): + DendriteLIF (S2 / S2q)
            def fn(mod, i, o, name=name):
                s = (o[0] if isinstance(o, tuple) else o).detach()
                r = rec.setdefault(name, [0., 0, None])
                r[0] += float(s.sum()); r[1] += s.numel()
                if isinstance(mod, PopulationFLIF):
                    a = s.reshape(-1, s.shape[-1]).amax(0)
                    r[2] = a if r[2] is None else torch.maximum(r[2], a)
                if isinstance(mod, DendriteLIF):                       # qa35: silent over the K D branch units; per-branch rates
                    a = s.reshape(-1, s.shape[-2] * s.shape[-1]).amax(0)
                    r[2] = a if r[2] is None else torch.maximum(r[2], a)
                    rk = rec.setdefault('__k__' + name, [torch.zeros(s.shape[-2], dtype=torch.float64), 0])
                    rk[0] += s.double().sum(dim=tuple(range(s.ndim - 2)) + (s.ndim - 1,)).cpu(); rk[1] += s.numel() // s.shape[-2]
            hs.append(m.register_forward_hook(fn))
    qn = []
    ssa = getattr(model.data_block[0], 'ssa', None) if hasattr(model, 'data_block') else None
    if ssa is not None and getattr(ssa, 'q_direct', False):
        hs.append(ssa.q_bn.register_forward_hook(lambda mod, i, o: qn.append(o.detach().double().norm(dim=1).mean().item())))
    idx = list(range(min(DIAG_N, len(ds))))
    xb = torch.stack([ds[i][0] for i in idx]).float().to(device)
    model(xb)
    functional.reset_net(model)
    for h in hs:
        h.remove()
    kb = {k[5:]: v for k, v in rec.items() if k.startswith('__k__')}  # qa35: per-branch firing of the DendriteLIF sites (empty otherwise)
    rec = {k: v for k, v in rec.items() if not k.startswith('__k__')}
    row = {f'fr:{k}': v[0] / max(1, v[1]) for k, v in rec.items()}
    row.update({f'silent:{k}': float((v[2] == 0).double().mean()) for k, v in rec.items() if v[2] is not None})
    row.update({f'frk{j}:{k}': float(v[0][j]) / max(1, v[1]) for k, v in kb.items() for j in range(v[0].numel())})
    row['q_norm'] = float(np.mean(qn)) if qn else float('nan')
    for k in ('neo', 'hippo', 'head'):
        row[f'gnorm_{k}'] = float('nan') if gnorm is None else gnorm[k]
    return row


def speaker_metrics(P, Y, units, data):
    pred = P.argmax(1)
    ste = data['spk_test'][units]
    out = {}
    for k, m in [('all', np.ones(len(units), bool))] + [(k, v[units]) for k, v in data['sub'].items()]:
        c = re_.confusion(Y[m], pred[m], P.shape[1])
        out[f'acc_{k}'] = float((pred[m] == Y[m]).mean())
        out[f'macro_f1_{k}'] = float(re_.f1s(c).mean())
        out[f'n_{k}'] = int(m.sum())
    for s in sorted(set(ste.tolist())):
        m = ste == s
        out[f'acc_spk{s}'] = float((pred[m] == Y[m]).mean())
    return out


def check_probs(P, Y, units, idx, labels, where):
    """BD P1-4: evaluation outputs checked before any argmax-based number is used: [n, 20], finite, rows sum to 1, the expected
    units (dataset indices) in order, labels = the source labels."""
    n = len(idx)
    if P.shape != (n, 20) or not np.isfinite(P).all():
        stop(f'{where}: probabilities shape {P.shape} (want ({n}, 20)) or non-finite values')
    if np.abs(P.sum(1) - 1.).max() > 1e-4 or P.min() < 0:
        stop(f'{where}: probability rows do not sum to 1')
    if not np.array_equal(np.asarray(units), np.asarray(idx)) or not np.array_equal(np.asarray(Y), np.asarray(labels)[idx]):
        stop(f'{where}: units / labels differ from the split')


def check_diag(rows, cond):
    """BD P1-4: diag.csv may miss only what is named: epoch -1 has no gradient norms / epoch time / validation accuracy; D has no
    Neocortex (no query norm, no silent-unit columns); every other value is finite."""
    for r in rows:
        for k, v in r.items():
            if k == 'epoch':
                continue
            allowed = (r['epoch'] == -1 and k.startswith('gnorm_')) or (cond == 'D' and k == 'q_norm')
            if isinstance(v, float) and not math.isfinite(v) and not allowed:
                stop(f'diag: epoch {r["epoch"]} {k} = {v}')
    if cond == 'D' and any(k.startswith('silent:') for r in rows for k in r):
        stop('diag: silent-unit columns for D')


@torch.no_grad()
def attention_ops(model, ds, device, bs):
    """BD P2-7 (report only; attn_ops.py's counter): additions in q k^T and A v that syops does not count, per test sample."""
    from layers import SSA_rel_scl
    cs = []
    for m in model.modules():
        if isinstance(m, SSA_rel_scl):
            m._op_counter = {}; cs.append(m._op_counter)
    model.eval(); model.train_mode = 'testing'
    n = 0
    for x, y, u in rd.loader(ds, bs, shuffle=False):
        functional.reset_net(model); model(x.float().to(device)); functional.reset_net(model)
        n += x.shape[0]
    for m in model.modules():
        if isinstance(m, SSA_rel_scl):
            del m._op_counter
    km = sorted({getattr(m, 'k_mem', 'none') or 'none' for m in model.modules() if isinstance(m, SSA_rel_scl)})
    if km == ['graded']:                                              # MODI 2026-12-24 (qa32 K_m): graded q x graded k = MACs (4.6
        if not cs or any(c.get('kv_cat_uncounted') or c.get('k_mem') != 'graded' or c.get('k_binary') is not False   # pJ), counted as
                         or c.get('v_binary') is not True for c in cs):                                             # run (x T_h) and
            stop('attention ops (K_m): keys not graded, values not 0 / 1, or an uncounted term')                    # once per token
        qk, q0, av = (sum(c[x] for c in cs) / n for x in ('qk', 'qk_step0', 'av'))                                 # pair (step 0;
        return dict(n=n, qk_mac_per_sample=qk, qk_mac_once_per_sample=q0, av_adds_per_sample=av,                    # q, k the same
                    attn_uJ=qk * 4.6e-6 + av * 0.9e-6, attn_uJ_once=q0 * 4.6e-6 + av * 0.9e-6)                      # at every step)
    if km not in (['none'], ['lif']):
        stop(f'attention ops: key source {km}')
    if not cs or not all(c.get('kv_binary', False) for c in cs) or any(c.get('kv_cat_uncounted') for c in cs):
        stop('attention ops: keys / values not 0 / 1, or an uncounted term')
    qk, av = sum(c['qk'] for c in cs) / n, sum(c['av'] for c in cs) / n
    return dict(n=n, qk_adds_per_sample=qk, av_adds_per_sample=av, attn_uJ=(qk + av) * 0.9e-6)


def load_selected(run_dir, device='cpu', linrec=None):
    """BD P2-2: the registered SHD evaluation weights of a finished run = model_state/checkpoint.pth (best validation), NOT
    best+model.pt (the last epoch, which load_mymodel(train=False) would read). The model is rebuilt from config.pt with the flag
    decided before the build (default: the trained one; another value is a separate numerical sensitivity analysis), the
    checkpoint is loaded strictly, and the linear-recurrence coefficients are checked again."""
    from types import SimpleNamespace
    from neurons import linrec_names
    cfg = torch.load(os.path.join(run_dir, 'model_state', 'config.pt'), map_location='cpu')
    a = SimpleNamespace(**dict(cfg, device=torch.device(device)))
    if linrec is not None:
        a.neo_linrec = int(linrec)
    model = LOAD_MODEL[a.model](a, True)
    model.load_state_dict(torch.load(os.path.join(run_dir, 'model_state', 'checkpoint.pth'), map_location='cpu'), strict=True)
    pops = [m for m in model.modules() if isinstance(m, PopulationFLIF)]
    if [m._linrec_coeff_problem() for m in pops if getattr(m, 'linrec', False)] != [None] * len(linrec_names(model)):
        stop('linear-recurrence coefficients changed by the checkpoint')
    if bool(linrec_names(model)) != bool(int(getattr(a, 'neo_linrec', 0) or 0)) and pops:
        stop('linear-recurrence state differs from the flag')
    return model.to(device), a


# MODI 2026-12-24 (qa32 / E34, Codex BQ P1-4): the run's own record of what it tested and wrote, made at the end of the run: sha256 of
# checkpoint.pth as read for the test evaluation (the same bytes are loaded) and of every artifact file of the run folder, in this
# order; a checkpoint that differs from the tested bytes at this point stops the run. Read by summarize_qa32_shd.py; listed by the
# qa32 driver's weight list. Written for every condition (an added text file; no other output changes).
RUN_HASH_FILES = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
                  'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv',
                  'log/attn_ops.csv', 'log/neuron_energy.csv')


def write_run_hashes(args, ck_sha):
    rd_ = os.path.dirname(os.path.normpath(args.save_log_path))
    if os.path.normpath(args.save_model_state_path) != os.path.join(rd_, 'model_state'):
        stop(f'run hashes: model_state {args.save_model_state_path} is not beside {args.save_log_path}')
    lines = []
    for rel in RUN_HASH_FILES:
        p = os.path.join(rd_, rel)
        if not os.path.isfile(p) or os.path.islink(p):
            stop(f'run hashes: {rel} missing or linked')
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        if rel == 'model_state/checkpoint.pth' and h.hexdigest() != ck_sha:
            stop('run hashes: checkpoint.pth changed after the test evaluation read it')
        lines.append(f'{h.hexdigest()}  {rel}\n')
    with open(os.path.join(args.save_log_path, 'run_hashes.sha256'), 'w') as f:
        f.write(''.join(lines))


def main():
    cfg = parse_arguments()
    args = Config(); args.set_args(cfg)
    if str(args.data).upper() != 'SHD' or int(args.patch_size) != 1 or int(args.token_step) != 1 or int(args.token_pad) != 0:
        stop('--data SHD --patch_size 1 --token_step 1 --token_pad 0 only')
    if float(args.alpha) != 0. or float(args.keep_ratio) != 0. or int(getattr(args, 'crop_tokens', 0) or 0):
        stop('--alpha 0 --keep_ratio 0, no crop')
    set_random_seed(args.seed)
    t0 = time.time()
    data = shd_data()
    args.num_classes, args.num_channels, args.seq_len = 20, 700, 100
    args.data_info = dict(split='speaker hold-out', val_speaker=VAL_SPK, **data['sizes'])
    print('data', args.data_info, flush=True)
    args.print_info()
    tag = cfg.tag if isinstance(cfg.tag, (list, tuple)) else [cfg.tag]
    cond = str(tag[0]).split('_pe')[0] if tag else ''
    want = f'{cond}_pe{int(args.ssa_pe)}'                             # MODI 2026-12-24 (qa33): + _ht<T_h> (T_h 1 / 2), _cz (causal)
    want += (f'_ht{int(args.hippo_T)}' if int(args.hippo_T) != 4 else '') + ('_cz' if int(getattr(args, 'attn_causal', 0) or 0) else '')
    if cond not in CONDS or str(tag[0]) != want:
        stop(f'--tag {tag}: want <F|M|S|P|L|D|Q0|Q1|Q2|Km|Kms|S2|S2q>_pe<ssa_pe>[_ht<1|2>][_cz] first ({want})')   # MODI 2026-12-24 (qa35): + S2 / S2q
    args.cond = cond
    model = LOAD_MODEL[args.model](args, True).to(args.device)
    functional.reset_net(model)
    check_model(args, model, cond)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_used = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith('weak_decoder.'))
    print(f'creating model >> number of parameters : {n_params}  used (no weak_decoder) {n_used}  tokens {model.num_patches}'
          f'  T {model.T}  T_h {model.T_h}', flush=True)
    args.model_params, args.model_params_used = n_params, n_used
    criterion = nn.CrossEntropyLoss().to(args.device)
    opt = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))))
    sched = get_scheduler(args.scheduler, opt, max_lr=args.max_lr, min_lr=min(1e-6, args.lr * 1e-2), max_epochs=args.epoch)
    if args.scheduler != 'cosine':
        stop('--scheduler cosine only')
    sched.step(0)
    logger = EpochLog(args.save_log_path, kids=0)
    dpath = os.path.join(args.save_log_path, 'diag.csv')
    drows = [dict(epoch=-1, **diag(model, data['val'], args.device))]
    best, best_epoch = -1., -1
    for epoch in range(args.epoch):
        te = time.time()
        dl = rd.loader(data['train'], args.batch_size, shuffle=True, seed=args.seed, epoch=epoch)
        tr, gn = train_epoch(model, dl, criterion, opt, args.device)
        P, Y, U = re_.predict(model, data['val'], args.device, bs=args.eval_bs)
        check_probs(P, Y, U, data['val'].idx, data['ytr'], f'epoch {epoch} validation')
        vm, _ = re_.metrics(P, Y, 'SHD')
        val = {'acc': vm['acc'], 'macro_f1': vm['macro_f1']}
        sched.step(epoch + 1)
        logger.write(epoch=epoch, lr=opt.param_groups[0]['lr'], train_result=tr, val_result=val)
        drows.append(dict(epoch=epoch, epoch_s=time.time() - te, val_acc=vm['acc'], **diag(model, data['val'], args.device, gn)))
        if vm['acc'] > best:                                           # strict: ties keep the earlier epoch
            best, best_epoch = vm['acc'], epoch
            torch.save(model.state_dict(), os.path.join(args.save_model_state_path, 'checkpoint.pth'))
        print(f'epoch {epoch} val acc {vm["acc"]:.4f} (best {best:.4f} @ {best_epoch}) epoch_s {time.time() - te:.1f} total {time.time() - t0:.0f}s',
              flush=True)
    check_diag(drows, cond)
    keys = list(dict.fromkeys(k for r in drows for k in r))
    with open(dpath, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in drows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    torch.save(model.state_dict(), os.path.join(args.save_model_state_path, 'best+model.pt'))   # framework name: the last epoch
    args.best_epoch, args.best_val_acc = best_epoch, best
    args.save_arg(); logger.close()
    with open(os.path.join(args.save_log_path, 'best_epoch.txt'), 'w') as f:
        f.write(f'{best_epoch} {best:.6f}\n')
    ckp = os.path.join(args.save_model_state_path, 'checkpoint.pth')   # MODI 2026-12-24 (qa32, Codex BQ P1-4): the tested bytes and
    with open(ckp, 'rb') as f:                                         # their sha256 (written to log/run_hashes.sha256 at the end)
        ck_bytes = f.read()
    ck_sha = hashlib.sha256(ck_bytes).hexdigest()
    model.load_state_dict(torch.load(io.BytesIO(ck_bytes), map_location=args.device))
    m = re_.final_test(args, model, data['test'], args.save_log_path, tag='best')
    z = np.load(os.path.join(args.save_log_path, 'test_probs.npz'))
    check_probs(z['P'], z['Y'], z['units'], np.arange(SIZES['test']), data['yte'], 'test')
    if int(np.load(SHD_NPZ)['y_test'].shape[0]) != SIZES['test'] or set(np.unique(data['spk_test']).tolist()) != set(range(12)):
        stop('test speakers are not 0 .. 11')
    sm = speaker_metrics(z['P'], z['Y'], z['units'], data)
    if abs(sm['acc_all'] - m['acc']) > 1e-12 or sm['n_all'] != SIZES['test']:
        stop('speaker metrics do not reproduce the test accuracy')
    with open(os.path.join(args.save_log_path, 'speaker_result.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(list(sm)); w.writerow([f'{v:.6f}' if isinstance(v, float) else v for v in sm.values()])
    print('speaker ' + ' '.join(f'{k}={v:.6f}' if isinstance(v, float) else f'{k}={v}' for k, v in sm.items()), flush=True)
    ao = attention_ops(model, data['test'], args.device, int(args.eval_bs))          # report only (BD P2-7)
    with open(os.path.join(args.save_log_path, 'attn_ops.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(list(ao)); w.writerow([f'{v:.6f}' if isinstance(v, float) else v for v in ao.values()])
    write_run_hashes(args, ck_sha)                                     # MODI 2026-12-24 (qa32, Codex BQ P1-4)
    print(f'done in {time.time() - t0:.0f}s')
    if torch.cuda.is_available():
        print(f'peak_mem_GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}')


if __name__ == '__main__':
    main()
