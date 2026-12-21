"""MODI 2026-12-22 (qa23 / E25; user request 12-21 item 2 "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부
task에 대해서 진행해보자"): post-hoc SWA from a stored run -- a pretrained-AdamW SWA variant taken from Algorithm 1 of the paper
(w_SWA <- w_hat, then K constant-lr epochs, one capture per epoch, w_SWA <- (w_SWA n + w) / (n + 1), then the BatchNorm statistics
recomputed for w_SWA). Nothing in train.py / train_forecast.py / the runners changes: this script reads a finished run (its
model_state/config.pt and weights), rebuilds the same model and loaders from that config and writes a new folder.

  --task mit  MIT-BIH VAL=1 runs of run_mitbih4.sh (w_hat = model_state/best+model.pt = the last epoch of the 30-epoch cosine run);
              budget B = the stored epoch count (30); validation metric = macro-F1 on the VAL=1 fold (val_one_epoch, as the run)
  --task ett  ETT rule (b) runs of run_ett_dual.sh / run_ett_mixer.sh (w_hat = model_state/checkpoint.pth = the lowest validation L1);
              budget B = epochs_run (the cost of the stored recipe, the third value of best_epoch_val_epochs); validation metric = the
              element-wise validation MAE (evaluate()['mae'], independent of the shuffled loader's batch order)
  K = ceil(swa_frac * B); lr of every parameter group = its make_adamw base lr x swa_lr_frac, constant (no scheduler, no warmup);
  a new AdamW with the run's own parameter groups (the stored runs keep no optimizer state). Seeds: MIT-BIH re-seeds every epoch (as
  train.py), ETT once before the loop (as train_forecast.py); every BatchNorm pass starts from set_random_seed(seed).

Arms (weights / BatchNorm statistics), all evaluated with the same functions:
  A0           w_hat / stored                 (gate: the recomputed validation metric and the whole test / energy row equal the run's)
  A0-BN        w_hat / recomputed
  SWA-last     w_K   / running (from the K epochs)
  SWA-last-BN  w_K   / recomputed
  SWA          mean(w_hat, w_1 .. w_K) / recomputed      (saved as model_state/best+model.pt; w_K as model_state/swa_last.pt)
BatchNorm recomputation: every _BatchNorm with running statistics is reset (momentum None = the cumulative mean of the batch
statistics), one training-mode forward pass over the training loader without gradients, functional.reset_net before and after
every batch; a BatchNorm that receives no batch stops the run (fail-closed).

Outputs (--out, must not exist): log/best_log_0.csv + train_0 / val_0 events (the K SWA epochs: train loss, validation of the
iterate -- a diagnostic, never a selection), logargs.txt, log/swa_result.json (validation, energy and metadata of every arm),
sealed/<arm>/ (the test-input pass of every arm: final+result.csv with the test metrics and the syops energy, its stdout; nothing
from it is printed), model_state/{config.pt, best+model.pt, swa_last.pt}. stdout ends with one RESULT line: validation and
energy columns only.
Source checks before anything is loaded (Codex audit AQ P1-1 / P1-2 / P2-1 / P2-2): the source is one entry of a registered
manifest (--sources, a committed json: raw file, line sha256, run folder, sha256 of config.pt / weights / best_log_0.csv /
final+result.csv, the config core sha256); the raw line is found by fields (a SKIP of the same cond / seed stops); every source path
is free of links; the config passes the registered recipe (RECIPE, recipe_check) and its core equals the manifest's; the source logs
are the registered schema (epochs 0 .. N-1, rule (b): b = the first argmin of the validation L1 and the RESULT val_loss_best, the
config best_epoch / epochs_run / best_val_loss); final+result.csv is one header + one row of the registered columns and its shared
fields equal the pinned RESULT row (compared silently). Data files may be reached through the worktree dataset links by design:
their absolute path, real path and sha256 are recorded and the sha256 must equal its pin.
usage (classification/): CUDA_VISIBLE_DEVICES=g python swa_posthoc.py --task mit|ett --raw <raw.txt> --cond <c> --seed <s>
       [--ds ETTh1 --pl 96] --line_sha <sha256 of the source RESULT line> --sources <manifest json> --out <new folder>
       [--k_force k --snap 1 --interp n]
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional

HERE = os.path.dirname(os.path.abspath(__file__))
MIT_DATA_SHA = {'5class_mitbih_train_7_187.csv': '211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906',
                '5class_mitbih_test_3_187.csv': '39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2'}
ETT_DATA_SHA = {'ETTh1.csv': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
                'ETTm1.csv': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'}
ARMS = ('A0', 'A0BN', 'LAST', 'LASTBN', 'SWA')
ENERGY_KEYS = ('total_fft_uJ', 'rho_neo', 'rho_hippo')             # + syn_energy_uJ / firing_rate per task (sealed())
F_COND, SF_COND = 'rd_pop_lif_memd', 'spkall_lif'
# the registered source recipe (values read from the 27 stored sources on 2026-12-22; Codex AQ P1-1): every key must be present
# with exactly this value; ETT also data == ds, data_path == ds + '.csv', pred_len == pl, seed == seed, best_epoch == b, epochs_run == N
RECIPE = {
    'ett': {'model': 'myModel', 'weight_decay': 0.06, 'wd_exclude_1d': 1, 'head_wd': 10.0, 'head_dropout': 0.1, 'cls_head_dropout': 0.0,
            'batch_size': 64, 'epoch': 50, 'patience': 3, 'val_per_epoch': 1, 'seq_len': 96, 'label_len': 48, 'scheduler': 'reduce',
            'patch_size': 8, 'tau_lr': 0.0, 'dh_lr': 0.0, 'neo_kd_w': 0.0, 'grad_clip': 0.0, 'mitbih_val': False, 'bias': False,
            'fc_head': 'flat', 'features': 'M', 'step_loss': 0, 'prefix_len': 0, 'aux_alpha': 0.0, 'past_aux_w': 0.0, 'ssa_pe': 0,
            'alpha': 0.1},
    'mit': {'model': 'myModel', 'lr': 0.01, 'weight_decay': 0.0001, 'wd_exclude_1d': 1, 'head_wd': None, 'cls_head_dropout': 0.0,
            'batch_size': 512, 'epoch': 30, 'val_per_epoch': 1, 'data': 'UEA', 'data_path': 'ECG', 'seq_len': 187, 'scheduler': 'cosine',
            'patch_size': 32, 'embed_dim': 384, 'num_heads': 8, 'tau_lr': 0.0, 'dh_lr': 0.0, 'neo_kd_w': 0.0, 'grad_clip': 0.0,
            'mitbih_val': True, 'max_lr': 0.005, 'warm_up_epoch': 0, 'lr_warmup': -1.0, 'bias': False, 'ssa_pe': 0,
            'num_classes': 5},
}
# the MIT-BIH auxiliary loss weight of the stored runner (run_mitbih4.sh: AUX = 0 for rd_*, the default 0.1 for spkall_lif; every
# stored Spikformer(DE) MIT-BIH row has aux=0.1); the SWA epochs use the config value, i.e. each model's own recipe
RECIPE_TC = {('mit', 'rd_pop_lif_memd'): {'alpha': 0.0}, ('mit', 'spkall_lif'): {'alpha': 0.1}}
RECIPE_DS = {'ETTh1': {'lr': 0.0005, 'embed_dim': 32, 'num_heads': 2}, 'ETTm1': {'lr': 0.001, 'embed_dim': 64, 'num_heads': 8}}
RECIPE_COND = {   # the registered structural difference between the two models (and nothing else, checked by the manifest builder)
    F_COND: {'neo_neuron': 'pop_lif', 'neo_readout': 'memd', 'neo_res': 'ms', 'neo_grad': 1.0, 'pop_soma_init': 0.5,
             'hippo_ssa': False, 'hippo_xattn': True, 'hippo_xattn_mode': 'query'},
    SF_COND: {'neo_neuron': 'sj_lif', 'neo_readout': 'spike', 'neo_res': 'none', 'neo_grad': 0.5, 'pop_soma_init': None,
              'hippo_ssa': True, 'hippo_xattn': False, 'hippo_xattn_mode': 'replace'},
}
COND_KEYS = set(RECIPE_COND[F_COND]) | {'alpha'}                    # the only config keys that may differ between F and SF
# config keys that differ between the runs of one (task, cond, ds) group (the manifest's core sha256 leaves them out)
VARY = ('best_epoch', 'best_val_loss', 'epochs_run', 'model_params', 'pred_len', 'save_log_path', 'save_model_state_path',
        'save_result_path', 'seed')
CSV_HEAD = {   # the registered final+result.csv columns (one header line, one row)
    'ett': ['weights', 'mse', 'mae', 'val_loss_best', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate',
            'syn_energy_uJ', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ',
            'rho_neo', 'rho_hippo', 'n_spiking_layers', 'kappa'],
    'mit': ['shuffle_replay', 'loss', 'overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'total_op', 'ACop', 'MACop',
            'capacity', 'firing_rate', 'energy', 'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4',
            'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo',
            'rho_hippo', 'n_spiking_layers', 'kappa', 'n_test'],
}
SRC_FILES = {'mit': ('model_state/config.pt', 'model_state/best+model.pt', 'log/best_log_0.csv', 'log/final+result.csv'),
             'ett': ('model_state/config.pt', 'model_state/checkpoint.pth', 'log/best_log_0.csv', 'log/final+result.csv')}


class Fail(Exception):
    pass


def src_key(task, cond, seed, ds=None, pl=None):
    return f'{task}|{cond}|{seed}' + (f'|{ds}|{pl}' if task == 'ett' else '')


def canon(v):
    """a stable text form of a config value (floats by repr, containers recursively)."""
    if isinstance(v, dict):
        return '{' + ','.join(f'{canon(k)}:{canon(v[k])}' for k in sorted(v, key=str)) + '}'
    if isinstance(v, (list, tuple)):
        return '[' + ','.join(canon(x) for x in v) + ']'
    return f'{type(v).__name__}:{v!r}'


def cfg_core_sha(cfg):
    return hashlib.sha256('\n'.join(f'{k}={canon(cfg[k])}' for k in sorted(cfg) if k not in VARY).encode()).hexdigest()


def recipe_check(cfg, task, cond, seed, ds=None, pl=None, b=None, N=None):
    """the registered recipe of a source config (fail-closed, names only in the message)."""
    want = dict(RECIPE[task])
    want.update(RECIPE_COND[cond])
    want.update(RECIPE_TC.get((task, cond), {}))
    if task == 'ett':
        want.update(RECIPE_DS[ds])
        want.update(data=ds, data_path=f'{ds}.csv', pred_len=int(pl), best_epoch=b, epochs_run=N)
    want['seed'] = int(seed)
    bad = [k for k, v in want.items() if k not in cfg or not same_val(cfg[k], v)]
    if bad:
        raise Fail(f'source config differs from the registered recipe in: {bad[:8]}')
    return len(want)


def same_val(got, want):
    """equal values of the same kind (None only with None, bool only with bool, int / float by value, else type and value)."""
    if want is None or got is None:
        return got is None and want is None
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is bool and type(want) is bool and got == want
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return float(got) == float(want)
    return type(got) is type(want) and got == want


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fields(line):
    """the k=v fields of a RESULT line, in order (a repeated key is an error)."""
    d = {}
    for tok in line.split()[1:]:
        if '=' not in tok:
            raise Fail(f'RESULT token without "=": {tok[:40]}')
        k, v = tok.split('=', 1)
        if k in d:
            raise Fail(f'RESULT key repeated: {k}')
        d[k] = v
    return d


def loose_fields(line):
    """the k=v tokens of any line (SKIP lines have free text); a repeated identifying key is an error."""
    d = {}
    for tok in line.split():
        if '=' not in tok:
            continue
        k, v = tok.split('=', 1)
        if k in d and k in ('cond', 'seed', 'ds', 'pl', 'val', 'pe'):
            raise Fail(f'a line repeats the identifying key {k}')
        d.setdefault(k, v)
    return d


def find_src(raw, task, cond, seed, ds, pl, line_sha):
    """the one RESULT line of (cond, seed[, ds, pl]) in raw, whose sha256 (no newline) is line_sha. Stops on a second RESULT of the
    key and on any SKIP of the same cond / seed that is not explicitly another setting (the MIT-BIH runner's SKIP lines carry no pe
    and two of its three forms no val: such a SKIP stops; an ETT SKIP carries ds / pl). Codex AQ P2-1."""
    hits, skips = [], 0
    for ln in open(raw, encoding='utf-8'):
        ln = ln.rstrip('\n')
        is_res, is_skip = ln.startswith('RESULT '), ln.startswith('SKIP')
        if not (is_res or is_skip):
            continue
        toks = fields(ln) if is_res else loose_fields(ln)
        if toks.get('cond') != cond or toks.get('seed') != str(seed):
            continue
        if task == 'ett':
            other = (toks.get('ds', ds) != ds or toks.get('pl', str(pl)) != str(pl)) if is_skip else \
                (toks.get('ds') != ds or toks.get('pl') != str(pl))
        else:
            other = (toks.get('val', '1') != '1' or toks.get('pe', '0') != '0') if is_skip else \
                (toks.get('val') != '1' or toks.get('pe') != '0')
        if other:
            continue
        if is_skip:
            skips += 1
        else:
            hits.append(ln)
    if skips or len(hits) != 1:
        raise Fail(f'source rows of {cond} seed {seed} {ds or ""} {pl or ""}: {len(hits)} RESULT, {skips} SKIP (need exactly 1, 0)')
    ln = hits[0]
    got = hashlib.sha256(ln.encode('utf-8')).hexdigest()
    if got != line_sha:
        raise Fail(f'source RESULT line sha256 {got[:16]} != pinned {line_sha[:16]}')
    return fields(ln), ln


def no_link(p):
    """p and every component of it are not symbolic links (realpath == abspath)."""
    a = os.path.abspath(p)
    if os.path.realpath(a) != a:
        raise Fail(f'a link in the path {a}')
    return a


def load_manifest(path, key):
    """the registered entry of one source (Codex AQ P1-1): raw, line_sha, dir, files {relative path: sha256}, cfg_core."""
    no_link(path)
    with open(path) as f:
        man = json.load(f, parse_constant=lambda c: (_ for _ in ()).throw(Fail(f'{path}: non-finite constant {c}')))
    if key not in man:
        raise Fail(f'{os.path.basename(path)}: no entry {key}')
    e = man[key]
    want = {'raw', 'line_sha', 'dir', 'files', 'cfg_core', 'b', 'N'}
    if set(e) != want:
        raise Fail(f'{os.path.basename(path)} {key}: entry keys {sorted(e)} != {sorted(want)}')
    return e


def csv_one(p, sep, task):
    """final+result.csv: exactly one header (the registered columns, no repeats) and one row of the same length."""
    no_link(p)
    rows = [l.rstrip('\n').split(sep) for l in open(p, encoding='utf-8') if l.strip()]
    if len(rows) != 2:
        raise Fail(f'{os.path.basename(p)}: {len(rows)} non-empty lines (want a header and one row)')
    h, v = rows
    if h != CSV_HEAD[task] or len(set(h)) != len(h) or len(v) != len(h):
        raise Fail(f'{os.path.basename(p)}: columns are not the registered {len(CSV_HEAD[task])} (got {len(h)} / {len(v)})')
    return h, v


def csv_vs_row(h, v, row, task):
    """the fields final+result.csv shares with the pinned RESULT row are equal (names only in a message)."""
    dd = dict(zip(h, v))
    pairs = [(k, dd[k], row[k]) for k in h if k in row and not (task == 'mit' and k == 'firing_rate')]
    if task == 'mit':                                                  # the runner strips the units (run_mitbih4.sh VALS)
        if not dd['firing_rate'].endswith(' %') or not dd['energy'].endswith(' uJ'):
            raise Fail('source final+result.csv: firing_rate / energy without their units')
        pairs.append(('firing_rate', dd['firing_rate'].replace(' %', ''), row['firing_rate']))
        pairs.append(('energy', dd['energy'].replace(' uJ', ''), row['syn_energy_uJ']))
    bad = [k for k, x, y in pairs if x != y]
    if bad:
        raise Fail(f'source final+result.csv differs from the pinned RESULT row in {bad[:8]} (values not printed)')
    return len(pairs)


def buf_snap(model, bn_names):
    """every buffer that is not a BatchNorm statistic (persistent or not, Codex AQ P2-3), as bytes."""
    out = {}
    for n, b in model.named_buffers():
        if is_bn_stat(n, bn_names):
            continue
        t = b.detach().cpu().contiguous()
        out[n] = (str(t.dtype), tuple(t.shape), t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
    return out


def same_snap(a, b, what):
    if list(a) != list(b):
        raise Fail(f'{what}: buffer names differ')
    bad = [n for n in a if a[n] != b[n]]
    if bad:
        raise Fail(f'{what}: non-BatchNorm buffers changed (bitwise): {bad[:6]}')
    return len(a)


def all_finite(model, what):
    bad = [n for n, p in model.named_parameters() if not bool(torch.isfinite(p).all())]
    bad += [n for n, b in model.named_buffers() if b.is_floating_point() and not bool(torch.isfinite(b).all())]
    if bad:
        raise Fail(f'{what}: non-finite parameters / buffers: {bad[:6]}')


# ---- weight average (Algorithm 1) ---------------------------------------------------------------------------------------------
class Avg:
    """float64 running mean of the named parameters: starts as an independent copy of the given model (w_hat = model 1), update()
    adds one capture: mean <- (mean n + w) / (n + 1). Buffers are not averaged (BatchNorm statistics are recomputed; every other
    buffer must be equal in all captures, checked by same_buffers)."""
    def __init__(self, model):
        self.names = [n for n, _ in model.named_parameters()]
        self.mean = {n: p.detach().to(torch.float64).clone() for n, p in model.named_parameters()}
        self.n = 1

    @torch.no_grad()
    def update(self, model):
        ps = dict(model.named_parameters())
        if list(ps) != self.names:
            raise Fail('parameter names changed during SWA')
        for n in self.names:
            self.mean[n].mul_(self.n).add_(ps[n].detach().to(torch.float64)).div_(self.n + 1)
        self.n += 1

    @torch.no_grad()
    def write(self, model):
        for n, p in model.named_parameters():
            p.copy_(self.mean[n].to(p.dtype))


def bn_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def is_bn_stat(key, bn_names):
    for n in bn_names:
        if key in (f'{n}.running_mean', f'{n}.running_var', f'{n}.num_batches_tracked'):
            return True
    return False


def same_buffers(sd_a, sd_b, param_names, bn_names):
    """every state_dict entry that is neither a parameter nor a BatchNorm statistic is bit-identical in sd_a and sd_b."""
    if list(sd_a) != list(sd_b):
        raise Fail('state_dict keys differ between captures')
    bad = [k for k in sd_a if k not in param_names and not is_bn_stat(k, bn_names) and not torch.equal(sd_a[k], sd_b[k])]
    if bad:
        raise Fail(f'non-parameter buffers changed during SWA: {bad[:6]}')
    return sum(1 for k in sd_a if k not in param_names and not is_bn_stat(k, bn_names))


@torch.no_grad()
def bn_recompute(model, loader, seed, device, set_random_seed):
    """reset every tracked BatchNorm, momentum None, one training-mode pass over loader (no gradient), reset_net around every batch.
    Restores the momenta and the entry modes (every module's .training and model.train_mode) also on an exception; fail-closed on a
    module that did not see exactly one update per batch, on non-finite statistics and on a changed non-BatchNorm buffer (persistent
    or not, bitwise). Returns (batches, {module: batches seen}). Codex AQ P2-3."""
    bns = [(n, m) for n, m in bn_modules(model) if m.track_running_stats]
    bnames = [n for n, _ in bn_modules(model)]
    mom = {n: m.momentum for n, m in bns}
    modes = {n: m.training for n, m in model.named_modules()}
    had_tm, tm = hasattr(model, 'train_mode'), getattr(model, 'train_mode', None)
    before = buf_snap(model, bnames)
    nb = 0
    try:
        for _, m in bns:
            m.reset_running_stats()
            m.momentum = None
        model.train(); model.train_mode = 'training'
        set_random_seed(seed)
        functional.reset_net(model)
        for batch in loader:
            model(batch[0].float().to(device))
            functional.reset_net(model)
            nb += 1
    finally:
        for n, m in bns:
            m.momentum = mom[n]
        for n, m in model.named_modules():
            m.training = modes[n]
        if had_tm:
            model.train_mode = tm
    seen = {n: int(m.num_batches_tracked.item()) for n, m in bns}
    off = [n for n, c in seen.items() if c != nb]
    if nb == 0 or off:
        raise Fail(f'BatchNorm updates != loader batches {nb} in the recomputation pass: {off[:4]}')
    bad = [n for n, m in bns if not (bool(torch.isfinite(m.running_mean).all()) and bool(torch.isfinite(m.running_var).all()))]
    if bad:
        raise Fail(f'non-finite recomputed BatchNorm statistics: {bad[:4]}')
    same_snap(before, buf_snap(model, bnames), 'BatchNorm recomputation')
    return nb, seen


def rel_dist(a, b, names):
    num = sum(float(((a[n].detach().double().cpu() - b[n].detach().double().cpu()) ** 2).sum()) for n in names)
    den = sum(float((b[n].detach().double().cpu() ** 2).sum()) for n in names)
    return math.sqrt(num / den)


def cpu_sd(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def step_report(opt, groups, names_of):
    """per group: the real AdamW update count of every parameter (optimizer.state[p]['step']; a parameter without a gradient is
    skipped by AdamW and keeps step 0), the nominal decay (1 - lr wd) ** calls and the range of the real per-parameter decay.
    Codex AQ P2-4."""
    for g, rec in zip(opt.param_groups, groups):
        st = []
        for p in g['params']:
            s = opt.state.get(p, {}).get('step', 0)
            st.append(int(s.item()) if torch.is_tensor(s) else int(s))
        f = 1. - g['lr'] * g['weight_decay']
        rec['tensors'] = len(st)
        rec['tensors_never_updated'] = sum(1 for s in st if s == 0)
        rec['never_updated_names'] = [names_of[id(p)] for p, s in zip(g['params'], st) if s == 0][:8]
        rec['step_min'], rec['step_max'] = (min(st), max(st)) if st else (0, 0)
        rec['decay_factor_nominal'] = f ** rec['steps']
        rec['decay_factor_real_min'] = f ** max(st) if st else 1.
        rec['decay_factor_real_max'] = f ** min(st) if st else 1.


# ---- main ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=('mit', 'ett'))
    ap.add_argument('--raw', required=True)
    ap.add_argument('--cond', required=True)
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--ds', default=None)
    ap.add_argument('--pl', default=None, type=int)
    ap.add_argument('--line_sha', required=True)
    ap.add_argument('--sources', required=True, help='the registered source manifest (json) holding this source')
    ap.add_argument('--out', required=True)
    ap.add_argument('--swa_frac', type=float, default=0.25)
    ap.add_argument('--swa_lr_frac', type=float, default=0.1)
    ap.add_argument('--k_force', type=int, default=0, help='smoke only: K instead of ceil(swa_frac B)')
    ap.add_argument('--snap', type=int, default=0, choices=(0, 1), help='smoke only: keep every capture for the offline check')
    ap.add_argument('--interp', type=int, default=0, help='report only: n + 1 points on the segment w_hat -> w_SWA (BN recomputed)')
    a = ap.parse_args()
    t0 = time.time()
    tm = {}                                                            # wall time per phase (s), Codex AQ P2-8
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if (a.task == 'ett') != (a.ds is not None and a.pl is not None):
        raise Fail('--ds / --pl: ETT only, both')
    if a.cond not in (F_COND, SF_COND):
        raise Fail(f'--cond {a.cond}: not a registered model')
    if not (0 < a.swa_frac <= 1 and 0 < a.swa_lr_frac <= 1) or a.k_force < 0 or a.interp < 0:
        raise Fail('--swa_frac / --swa_lr_frac in (0, 1], --k_force / --interp >= 0')
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise Fail(f'--out exists (no reuse): {out}')
    no_link(os.path.dirname(out))
    raw = no_link(a.raw)
    key = src_key(a.task, a.cond, a.seed, a.ds, a.pl)
    man = load_manifest(a.sources, key)
    if os.path.abspath(man['raw']) != raw or man['line_sha'] != a.line_sha:
        raise Fail(f'{key}: --raw / --line_sha are not the manifest entry')
    row, line = find_src(raw, a.task, a.cond, a.seed, a.ds, a.pl, a.line_sha)
    D = no_link(row['dir'])
    if D != man['dir'] or not os.path.isdir(D):
        raise Fail(f'source run folder {D} is not the manifest entry or is missing')
    if out == D or out.startswith(D + os.sep) or D.startswith(out + os.sep):
        raise Fail('--out and the source run folder are nested')
    if set(man['files']) != set(SRC_FILES[a.task]):
        raise Fail(f'{key}: manifest files {sorted(man["files"])} != {list(SRC_FILES[a.task])}')
    for rel in SRC_FILES[a.task]:                                      # every source file pinned before it is read
        p = no_link(os.path.join(D, rel))
        if not os.path.isfile(p) or sha256(p) != man['files'][rel]:
            raise Fail(f'source file {rel}: missing or sha256 differs from the manifest')
    cfg_p, w_p, blog_p, fres_p = (os.path.join(D, rel) for rel in SRC_FILES[a.task])
    src_hash = dict(man['files'])
    src_hash['raw_line'] = a.line_sha
    cfg = torch.load(cfg_p, map_location='cpu')
    if cfg_core_sha(cfg) != man['cfg_core']:
        raise Fail(f'{key}: config core sha256 differs from the manifest')
    if a.task == 'mit':
        b_src, N_src = 29, 30
    else:
        b_s, bv_s, N_s = row['best_epoch_val_epochs'].split(':')
        b_src, N_src = int(b_s), int(N_s)
        if N_src != min(b_src + 4, 50) or bv_s != row['val_loss_best'] or not 0 <= b_src < N_src <= 50:
            raise Fail(f'source best:val:epochs {row["best_epoch_val_epochs"]} is not rule (b) (epochs = min(best + 4, 50))')
    if (man['b'], man['N']) != (b_src, N_src):
        raise Fail(f'{key}: b / N {b_src} / {N_src} != the manifest {man["b"]} / {man["N"]}')
    n_recipe = recipe_check(cfg, a.task, a.cond, a.seed, a.ds, a.pl, b_src if a.task == 'ett' else None,
                            N_src if a.task == 'ett' else None)
    if os.path.abspath(cfg['save_result_path']) != D:
        raise Fail('config.pt save_result_path is not the source run folder')
    # the source logs (Codex AQ P1-2): registered schema, epochs 0 .. N-1, the selection consistent with the row and the config
    no_link(blog_p)
    with open(blog_p) as f:
        log_rows = list(csv.DictReader(f))
    ep = [r['epoch'] for r in log_rows]
    if ep != [str(i) for i in range(N_src)]:
        raise Fail(f'source best_log_0.csv epochs are not 0 .. {N_src - 1} in order')
    if a.task == 'mit':
        if f"{float(log_rows[-1]['val_f1']):.6f}" != row['val_f1'] or f"{float(log_rows[-1]['val_tot_acc']):.6f}" != row['val_tot_acc']:
            raise Fail('source best_log_0.csv last val_f1 / val_tot_acc != the RESULT row')
        if row.get('epochs_run') != '30' or row.get('epochs') != '30':
            raise Fail('source RESULT epochs / epochs_run != 30')
    else:
        vl = [float(r['val_loss']) for r in log_rows]
        if not all(math.isfinite(x) for x in vl) or vl.index(min(vl)) != b_src:
            raise Fail('source best_log_0.csv: the best epoch is not the first minimum of the validation L1')
        if f'{vl[b_src]:.6f}' != row['val_loss_best'] or f"{float(cfg['best_val_loss']):.6f}" != row['val_loss_best']:
            raise Fail('source best_log_0.csv / config.pt best validation L1 != the RESULT val_loss_best')
    sep = ', ' if a.task == 'mit' else ','
    src_h, src_v = csv_one(fres_p, sep, a.task)
    n_shared = csv_vs_row(src_h, src_v, row, a.task)
    tm['source_checks'] = time.time() - t0

    os.makedirs(os.path.join(out, 'log'))
    os.makedirs(os.path.join(out, 'model_state'))
    from config import Config, set_random_seed
    from load_model import LOAD_MODEL
    from utils import make_adamw, EpochLog, get_class_weights
    args = Config()
    for k, v in cfg.items():
        setattr(args, k, v)
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.save_result_path = out
    args.save_log_path = os.path.join(out, 'log')
    args.save_model_state_path = os.path.join(out, 'model_state')
    dev = args.device

    # data files (sha256 of the real files)
    if a.task == 'mit':
        data_files = [os.path.join(args.root_path, f) for f in MIT_DATA_SHA]
        pins = MIT_DATA_SHA
    else:
        data_files = [os.path.join(args.root_path, args.data_path)]
        pins = ETT_DATA_SHA
        if args.data != a.ds or int(args.pred_len) != a.pl or int(args.seq_len) != 96:
            raise Fail(f'config data / pred_len / seq_len {args.data} / {args.pred_len} / {args.seq_len} != the row')
    data_rec = []
    for p in data_files:                                               # links allowed by design (worktree dataset links); content pinned
        h = sha256(os.path.realpath(p))
        if h != pins.get(os.path.basename(p)):
            raise Fail(f'data file sha256 differs from its pin: {os.path.basename(p)}')
        data_rec.append({'path': os.path.abspath(p), 'real': os.path.realpath(p), 'sha256': h})

    # loaders and model, in the source scripts' order
    set_random_seed(args.seed)
    if a.task == 'mit':
        import train as T
        import test as TT
        from dataloader import create_loader
        if not getattr(args, 'mitbih_val', False) or args.scheduler != 'cosine' or int(args.epoch) != 30:
            raise Fail('MIT-BIH: the source must be a VAL=1 30-epoch cosine run')
        loader, cns = create_loader(train=True, batch_size=args.batch_size, num_classes=args.num_classes,
                                    data_root=args.root_path + '/5class_mitbih_train_7_187.csv', train_val_ratio=[4, 1],
                                    data_window_size=187, sampling='None', num_workers=args.num_workers)
        train_dl, val_dl = loader
        model = LOAD_MODEL[args.model](args, True)
        model.grad_clip = getattr(args, 'grad_clip', 0.0)
        model = model.to(dev)
        crit = nn.CrossEntropyLoss(weight=get_class_weights(class_num_samples=cns)).to(dev)
        vcrit = nn.CrossEntropyLoss().to(dev)
        B = int(args.epoch)
    else:
        import train_forecast as T
        from data_provider.data_factory import data_provider
        from forecast_wrap import Forecaster
        for k, want in (('prefix_len', 0), ('aux_alpha', 0.0), ('past_aux_w', 0.0), ('step_loss', 0)):
            if getattr(args, k, want) != want:
                raise Fail(f'ETT: {k} = {getattr(args, k)} is not supported here')
        if int(getattr(args, 'val_per_epoch', 1)) != 1 or args.scheduler != 'reduce':
            raise Fail('ETT: the source must be a rule (b) run (one validation per epoch, ReduceLROnPlateau)')
        fc = argparse.Namespace(**{k: getattr(args, k) for k in ('embed', 'freq', 'label_len', 'pred_len', 'features', 'target',
                                                                  'num_workers')})
        da = T.data_args(args, fc)
        _, train_dl = data_provider(da, 'train')
        _, val_dl = data_provider(da, 'val')
        _, test_dl = data_provider(da, 'test')
        inner = LOAD_MODEL[args.model](args, True)
        model = Forecaster(inner, args.embed_dim, args.pred_len, bias=args.bias, head_kind=getattr(args, 'fc_head', 'flat'),
                           head_dim=getattr(args, 'fc_head_dim', 8), seq_len=args.seq_len, head_dropout=args.head_dropout,
                           prefix_len=0, prefix_use='none', prefix_mode='real', shuffle_seed=int(args.seed)).to(dev)
        B = N_src
    functional.reset_net(model)
    sd_hat = torch.load(w_p, map_location='cpu')
    model.load_state_dict(sd_hat, strict=True)
    sd_hat = cpu_sd(model)
    pnames = [n for n, _ in model.named_parameters()]
    bnames = [n for n, _ in bn_modules(model)]
    all_finite(model, 'w_hat')
    buf0 = buf_snap(model, bnames)
    args.print_info()                                                  # -> <out>/logargs.txt (save_log_path + 'args.txt')

    def val_metrics():
        if a.task == 'mit':
            model.train_mode = 'training'                              # as in train.py: val_one_epoch runs after train_one_epoch
            v = T.val_one_epoch(model, val_dl, vcrit, args.num_classes, args.alpha, dev)
            return {'f1': v['f1'], 'tot_acc': v['tot_acc'], 'loss': v['loss']}
        v = T.evaluate(model, val_dl, args.pred_len, dev)
        return {'mae': v['mae'], 'mse': v['mse'], 'l1': v['loss']}

    def sealed(arm):
        """the test-input pass of the current weights (test metrics + syops energy) into sealed/<arm>; stdout to a file there.
        Returns the energy columns only (strings as printed) and the (header, row) of final+result.csv for the A0 gate."""
        d = os.path.join(out, 'sealed', arm)
        os.makedirs(d)
        with open(os.path.join(d, 'stdout.txt'), 'w') as fo, contextlib.redirect_stdout(fo):
            if a.task == 'mit':
                keep = args.save_log_path
                args.save_log_path = d
                try:
                    TT.evaluation(args=args, model=model)
                finally:
                    args.save_log_path = keep
            else:
                keep = getattr(args, 'best_val_loss', float('nan'))
                if arm != 'A0':
                    args.best_val_loss = float('nan')                  # final_test copies this attribute; only A0's is the source's
                try:
                    T.final_test(args, model, test_dl, d, args.pred_len, 'best' if arm == 'A0' else arm)
                finally:
                    args.best_val_loss = keep
        h, v = csv_one(os.path.join(d, 'final+result.csv'), sep, a.task)
        dd = dict(zip(h, v))
        en = {k: dd[k] for k in ENERGY_KEYS}
        if a.task == 'mit':
            en['firing_rate'] = dd['firing_rate'].replace(' %', '')
            en['syn_energy_uJ'] = dd['energy'].replace(' uJ', '')
        else:
            en['syn_energy_uJ'] = dd['syn_energy_uJ']
            en['firing_rate'] = dd['syops_firing_rate']
        return en, (h, v)

    res = {'task': a.task, 'cond': a.cond, 'seed': a.seed, 'ds': a.ds, 'pl': a.pl, 'key': key, 'source_dir': D,
           'source_raw': raw, 'source_hash': src_hash, 'source_cfg_core': man['cfg_core'], 'sources_manifest': os.path.abspath(a.sources),
           'recipe_keys_checked': n_recipe, 'source_csv_fields_vs_row': n_shared, 'data': data_rec,
           'b': b_src, 'N': N_src, 'B': B, 'swa_frac': a.swa_frac, 'swa_lr_frac': a.swa_lr_frac, 'arms': {}}
    # ---- A0 gate: the recomputed validation metric and the whole test / energy row equal the source run's -------------------------
    t1 = time.time()
    model.eval()
    vA0 = val_metrics()
    if a.task == 'mit':
        want = f"{float(log_rows[-1]['val_f1']):.6f}"
        got = f"{vA0['f1']:.6f}"
    else:
        want = f"{float(log_rows[b_src]['val_mae']):.6f}"
        got = f"{vA0['mae']:.6f}"
        res['A0_val_l1_recomputed_vs_stored'] = [f"{vA0['l1']:.6f}", row['val_loss_best']]   # shuffled batch order: report only
    if got != want:
        raise Fail(f'A0 gate: recomputed validation {got} != stored {want}')
    res['gate'] = {'val': [got, want]}
    tm['gate_val'] = time.time() - t1
    print(f'A0 validation gate PASS: {got} = stored', flush=True)

    # ---- SWA phase ----------------------------------------------------------------------------------------------------------------
    t1 = time.time()
    K = a.k_force if a.k_force else int(math.ceil(a.swa_frac * B - 1e-12))
    opt = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))),
                     tau_lr=float(getattr(args, 'tau_lr', 0.) or 0.), dh_lr=float(getattr(args, 'dh_lr', 0.) or 0.),
                     head_wd=getattr(args, 'head_wd', None),
                     kd_wd=(float(args.neo_kd_wd) if float(getattr(args, 'neo_kd_w', 0.) or 0.) > 0 else None))
    groups = []
    for g in opt.param_groups:
        base = float(g['lr'])
        g['lr'] = base * a.swa_lr_frac
        groups.append({'n_params': int(sum(p.numel() for p in g['params'])), 'base_lr': base, 'lr': g['lr'],
                       'weight_decay': float(g['weight_decay'])})
    lr0 = [g['lr'] for g in opt.param_groups]
    avg = Avg(model)
    snaps = [copy.deepcopy(avg.mean)] if a.snap else None
    logger = EpochLog(args.save_log_path, kids=0)
    steps = 0
    kd_w = float(getattr(model.inner if a.task == 'ett' else model, 'neo_kd_w', 0.) or 0.)
    if a.task == 'ett':
        set_random_seed(args.seed)                                     # as train_forecast.py: once before the epoch loop
    for k in range(K):
        if a.task == 'mit':
            set_random_seed(args.seed)                                 # as train.py: every epoch
            tr = T.train_one_epoch(model, train_dl, crit, opt, args.alpha, dev)
            va = T.val_one_epoch(model, val_dl, vcrit, args.num_classes, args.alpha, dev)
            vlog = {'loss': va['loss'], 'f1': va['f1'], 'tot_acc': va['tot_acc']}
        else:
            tr = T.train_epoch(model, train_dl, opt, args.pred_len, dev, kd_w=kd_w)
            va = T.evaluate(model, val_dl, args.pred_len, dev)
            vlog = {'loss': va['loss'], 'mse': va['mse'], 'mae': va['mae']}
        steps += len(train_dl)
        if [g['lr'] for g in opt.param_groups] != lr0:
            raise Fail('a group lr changed during SWA')
        if not (math.isfinite(float(tr['loss'])) and math.isfinite(float(va['loss']))):
            raise Fail(f'SWA epoch {k + 1}: non-finite train / validation loss')
        all_finite(model, f'SWA epoch {k + 1}')
        logger.write(epoch=k, lr=opt.param_groups[0]['lr'], train_result=tr, val_result=vlog)
        avg.update(model)
        if snaps is not None:
            snaps.append({n: p.detach().to(torch.float64).clone() for n, p in model.named_parameters()})
        print(f'swa epoch {k + 1} / {K}: train loss {tr["loss"]:.6f}, captures {avg.n} {time.time() - t0:.0f}s', flush=True)
    logger.close()
    for g in groups:
        g['steps'] = steps                                             # optimizer calls (the nominal count)
    step_report(opt, groups, {id(p): n for n, p in model.named_parameters()})
    sd_K = cpu_sd(model)
    n_buf = same_buffers(sd_hat, sd_K, set(pnames), bnames)
    n_buf_all = same_snap(buf0, buf_snap(model, bnames), 'SWA phase')
    if not all(bool(torch.isfinite(v).all()) for v in avg.mean.values()):
        raise Fail('non-finite weight average')
    res.update(K=K, n_models=avg.n, steps=steps, groups=groups, n_other_buffers=n_buf, n_other_buffers_all=n_buf_all,
               move_last=rel_dist(sd_K, sd_hat, pnames))
    tm['swa_train'] = time.time() - t1
    mean_sd = {n: avg.mean[n] for n in pnames}
    res['move_swa'] = rel_dist(mean_sd, sd_hat, pnames)
    res['swa_to_last'] = rel_dist(mean_sd, sd_K, pnames)
    if snaps is not None:                                              # offline mean of the kept captures vs the running mean
        off = {n: sum(s[n].cpu() for s in snaps) / len(snaps) for n in pnames}
        res['snap_check'] = {'captures': len(snaps), 'max_abs_diff_f64': max(float((off[n] - avg.mean[n].cpu()).abs().max()) for n in pnames)}

    # ---- arms -----------------------------------------------------------------------------------------------------------------------
    bn_info = {}

    def load(sd):
        model.load_state_dict({k: v.to(dev) for k, v in sd.items()}, strict=True)

    tm['bn'], tm['sealed'] = 0., 0.

    def bn(arm):
        t_ = time.time()
        bn_info[arm] = bn_recompute(model, train_dl, args.seed, dev, set_random_seed)
        tm['bn'] += time.time() - t_

    def seal(arm):
        t_ = time.time()
        r_ = sealed(arm)
        tm['sealed'] += time.time() - t_
        return r_

    # A0 test / energy gate first (after training, so that the syops / firing-rate hooks of a test pass never precede a training step)
    load(sd_hat); model.eval()
    enA0, (hA0, vA0row) = seal('A0')
    if src_h != hA0 or len(src_v) != len(vA0row):
        raise Fail('A0 gate: final+result.csv columns differ from the source run')
    diff = [h for h, x, y in zip(src_h, src_v, vA0row) if x != y]
    if diff:
        raise Fail(f'A0 gate: {len(diff)} test / energy fields differ: {diff[:8]} (values not printed)')
    res['gate']['test_row_fields_equal'] = len(src_h)
    res['arms']['A0'] = {'val': vA0, 'energy': enA0}
    print(f'A0 test / energy gate PASS: {len(src_h)} fields equal (values not printed)', flush=True)
    load(sd_K); model.eval()
    res['arms']['LAST'] = {'val': val_metrics(), 'energy': seal('LAST')[0]}
    load(sd_K)
    bn('LASTBN')
    res['arms']['LASTBN'] = {'val': val_metrics(), 'energy': seal('LASTBN')[0]}
    load(sd_K); avg.write(model)
    bn('SWA')
    all_finite(model, 'SWA arm')
    res['arms']['SWA'] = {'val': val_metrics(), 'energy': seal('SWA')[0]}
    torch.save(model.state_dict(), os.path.join(args.save_model_state_path, 'best+model.pt'))
    torch.save(sd_K, os.path.join(args.save_model_state_path, 'swa_last.pt'))
    load(sd_hat)
    bn('A0BN')
    res['arms']['A0BN'] = {'val': val_metrics(), 'energy': seal('A0BN')[0]}
    res['bn'] = {k: {'batches': v[0], 'modules': len(v[1]), 'min_seen': min(v[1].values()), 'max_seen': max(v[1].values())}
                 for k, v in bn_info.items()}
    for arm in ARMS:
        for k_, x_ in res['arms'][arm]['val'].items():
            if not math.isfinite(float(x_)):
                raise Fail(f'arm {arm}: non-finite validation {k_}')
    if a.interp:                                                       # report only: w(t) = (1 - t) w_hat + t w_SWA, BN recomputed
        t1 = time.time()
        pts = []
        for j in range(a.interp + 1):
            t = j / a.interp
            load(sd_K)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(((1 - t) * sd_hat[n].double().to(dev) + t * avg.mean[n].to(dev)).to(p.dtype))
            bn_recompute(model, train_dl, args.seed, dev, set_random_seed)
            pts.append({'t': t, 'val': val_metrics()})
        res['interp'] = pts
        tm['interp'] = time.time() - t1
    for rel in SRC_FILES[a.task]:
        if sha256(os.path.join(D, rel)) != src_hash[rel]:
            raise Fail(f'the source file {rel} changed during the run')
    args.swa = {k: res[k] for k in ('K', 'n_models', 'steps', 'b', 'N', 'B', 'swa_frac', 'swa_lr_frac')}
    args.swa_source = D
    args.save_arg()
    res['time_s'] = time.time() - t0
    res['phase_s'] = tm
    res['gpu_peak_alloc_MiB'] = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    res['gpu_peak_reserved_MiB'] = (torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else None
    with open(os.path.join(args.save_log_path, 'swa_result.json'), 'w') as f:
        json.dump(res, f, indent=1, default=str, allow_nan=False)
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        sha = 'unknown'
    vk = 'f1' if a.task == 'mit' else 'mae'
    parts = [f'exp=nsmt_flif_v1_swa task={a.task} cond={a.cond} seed={a.seed}']
    if a.task == 'ett':
        parts.append(f'ds={a.ds} pl={a.pl}')
    parts.append(f'b={b_src} N={N_src} B={B} K={K} n_models={avg.n} steps={steps} lr_frac={a.swa_lr_frac:g} swa_frac={a.swa_frac:g}')
    parts.append(' '.join(f'v{vk}_{arm}={res["arms"][arm]["val"][vk]:.6f}' for arm in ARMS))
    parts.append(' '.join(f'fft_{arm}={res["arms"][arm]["energy"]["total_fft_uJ"]}' for arm in ARMS))
    parts.append(f'rho_neo_A0={res["arms"]["A0"]["energy"]["rho_neo"]} rho_neo_SWA={res["arms"]["SWA"]["energy"]["rho_neo"]}')
    parts.append(f'rho_hippo_A0={res["arms"]["A0"]["energy"]["rho_hippo"]} rho_hippo_SWA={res["arms"]["SWA"]["energy"]["rho_hippo"]}')
    parts.append(f'move_last={res["move_last"]:.6e} move_swa={res["move_swa"]:.6e} bn_batches={res["bn"]["SWA"]["batches"]}')
    parts.append(f'gate=PASS src_line_sha={a.line_sha} w_sha={src_hash[SRC_FILES[a.task][1]]} time_s={res["time_s"]:.0f} sha={sha} dir={out}')
    print('RESULT ' + ' '.join(parts), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Fail as e:
        print(f'SWA STOP: {e}', flush=True)
        sys.exit(1)
