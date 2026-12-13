"""MODI 2026-12-13 (user requests 12-12 items 1, 3, 5, 6, 7; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-13, driver
scripts/qa13_driver.sh): the judgments of the qa13 training batch. Fail-closed: any missing / duplicate / foreign row, SKIP, non-finite
value, a new suite at another sha than the reproduction gate, a stored suite at another training sha than registered, a run folder
outside its suite / without its markers / missing / a symbolic link / shared -> STOP, nothing judged.

Base model pop LIF (나) rd_pop_lif_memd. ETT: input 96, patch 8 / stride 4, H720, recipe hwd 10 / drop 0.1, 4 datasets x seeds
42 / 7 / 2026 (12 pairs). MIT-BIH: stored protocol (patch 32 / stride 16, 30 epochs, last epoch) x 3 seeds, except item 6 (VAL=1:
fold 0 of the training file is the validation set; every item-6 judgment reads the last-epoch validation macro-F1 val_f1; the runner
still scores the test file after training (--test), so those rows carry test columns too: they are checked for format / range only and
never used to choose or judge -- Codex implementation audit 2026-12-13 P2-4 corrected the earlier wording "not read"; the item-6
energy is the syops count of the test-set forward (label-free), reported).
Operating rules (not significance tests): ETT R = mean pair (MSE_A / MSE_B - 1) in %, better / worse R <= -1 / >= +1 with >= 8 of 12
pairs; bar = 4-dataset mean MSE and MAE both >= 0.001 lower and energy (syops, ratio of means) <= 1.5x. MIT-BIH: mean macro-F1
difference >= +0.5 / <= -0.5 %p with >= 2 of 3 seeds; bar >= +0.1 %p and energy <= 1.5x. Interactions (registered): ETT on
100 ln(MSE ratio) per pair, clear if |mean| >= 1 with >= 8 of 12 pairs of that sign; MIT-BIH in %p, clear if |mean| >= 0.5 with
>= 2 of 3 seeds of that sign.
  item 1  tauh = Neocortex branch time constants 2 / 4 / 8 / 16 (fixed); teps = the same + learnable offsets tanh(eps), 4 per neuron
          module (--neo_tau_eps layer). Main: tauh - base, teps - tauh; report / bar: teps - base.
  item 3  MIT-BIH readouts through BatchNorm only: memr (post-reset membrane), spkd (spike) vs the stored memd (pre-reset membrane).
          The pre-reset readout is kept unless a new readout passes the bar.
  item 5  2 x 2 (+1): path {full Neocortex, Neocortex removed (query = embedding current through BatchNorm), memoryless Neocortex} x
          relative position bias {off (stored), on (PE=1)}. Bias gain g = 100 ln(MSE_off / MSE_on) (ETT) / F1_on - F1_off (MIT-BIH);
          interactions I_U = g_removed - g_full, I_M = g_memoryless - g_full; single effects reported; label from the registered table.
          Spikformer(DE) PE=1 vs Spikformer(DE) PE=0 and base vs Spikformer(DE) PE=1 (architecture-level report).
  item 6  MIT-BIH, VAL=1, val_f1: base (11 tokens) / patch 8 (46) / patch 8 + attention scale x 11/46 / patch 8 90 epochs (warm-up 6) /
          same 46 anchors with 32-sample context (patch 32 stride 4 left pad 24) and its memoryless / Neocortex-removed controls /
          11-token memoryless / Neocortex-removed. drop precondition: patch 8 - base 'worse'. Recovery: r_pooled = mean(X - P8) /
          mean(base - P8); partial = r_pooled >= 0.5 & mean(X - P8) >= +0.5 %p & >= 2 of 3 seeds higher (only when the drop holds).
          Neocortex contribution: gap = model - control (46 anchors and 11 tokens); interaction gap_46 - gap_11.
          Retrain (VAL=0, later stage, not here): the partial-recovery setting with the highest mean val_f1.
  item 7  idea B (kd) ablations: order (nshuf), memory (nml), T = N (ntrep: each token alone, repeated 4 times), Neocortex (nqu).
          gap g_m,c = 100 ln(MSE_m / MSE_c) (ETT), F1_m - F1_c (MIT-BIH); I_c = g_kd,c - g_base,c (ETT: negative = the kd gap is
          larger; MIT-BIH: positive = larger). Primary: order. Neocortex: the same control on both sides, I = kd - base (not a vote).
          Performance adoption of idea B unchanged (stored kd vs base); mechanistic label (Codex audit 12-13 P2-12: a candidate only):
          the primary interaction 'kd gap larger' on >= 1 task and not 'kd gap smaller' on the other -> 'candidate mechanistic variant'
          (the registered post-pool diagnostics decide; the order interaction alone does not keep it).
Codex implementation audit 2026-12-13 additions (fail-closed): (P2-8) every raw.txt the judge reads is scanned first: each non-empty
line must be a RESULT line whose tokens are key=value with non-empty parts and no repeated key (SKIP and any other line -> STOP);
(P2-7) every selected row (new and stored) has exactly the runner's RESULT field set (ETT KE, MIT-BIH KM, + pt / kdw / patch / stride
/ lpad / asm / wu / val_f1 / val_tot_acc as its condition implies); value ranges (MSE, MAE, energy > 0; F1, accuracy, val_f1 in
(0, 1]; rho in [0, 1]; MIT-BIH epochs_run = epochs, aux = the runner value (0.1 for Spikformer(DE), 0 otherwise), alpha 0.5); its run folder holds model_state/config.pt and the weight files
(ETT checkpoint.pth + best+model.pt, MIT-BIH best+model.pt; regular, non-empty files), and config.pt matches the registered condition
(seed, PE, neuron, readout, branch taus, tau_eps, init, query-u0, memoryless, shuffle, T = N repeats, kd weight, task fields; an
argument absent from an older config counts as its default); the sha256 of every weight file is written to the decision file;
(P2-9) every verdict / bar / interaction / recovery label is recomputed with each printed value moved by half a unit of its last
printed digit in the worst direction: a label that flips is marked 'rounding boundary' and withheld; (P1-2) the item-5 table takes
the Neocortex single effect (full vs removed at PE off), the bias single effect (bias on vs off without the Neocortex) and the
interaction: 'partially overlapping' needs both single effects beneficial and a positive interaction; a negative interaction is
called synergy only when both single effects are beneficial.
--grid-only: load and audit every row (no readings), print GRID PASS (the driver runs it before ALL DONE).
usage (forecasting folder): python summarize_qa13_judge.py [--res results] [--cls ../classification/results] [--out dir]
  -> <out>/flif-v1-qa13-summary.md, <out>/flif-v1-qa13-decision.json
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics as st
import sys

import summarize_hd01 as S
import summarize_nqu as Q
import summarize_fabk as FB
import summarize_qa13 as G
from summarize_hwd import num, rows, stop
from summarize_hdrop import OTHER

HERE = os.path.dirname(os.path.abspath(__file__))
POP, WO, NML, NQU = Q.POP, Q.WO, Q.NML, Q.NQU
NSHUF, NTREP, KD = POP + '_nshuf', POP + '_ntrep', POP + '_kd'
SEEDS, DSS, K4, D1, D2 = Q.SEEDS, Q.DSS, Q.K4, Q.D1, Q.D2
HT = '2,4,8,16'
HTM = '_pt' + HT.replace(',', '-') + '_'
KDW = FB.KDW
ASMV = '0.2391304'
ASMF = f'_asm{float(ASMV):g}_'          # the run folder writes the value with :g (0.23913), the tag and RESULT the env string
NEED = math.ceil(2 * len(K4) / 3)
MKE = ('_nope_', '_nomem_', '_nqu_', '_nshuf_', '_ntrep4_', '_teps', '_kd', '_pt', '_nromemr_', '_nrospkd_')
MKM = MKE + ('_nromemd_', '_mbval_', '_lpad', '_asm', '_ts', '_tp_', '_wu')
STE = dict(base=('flif-v1-ett-hdrop0.1', POP, '1bc86ed99', DSS), D=('flif-v1-ett-hd01-wo96', WO, '024e4ef91', DSS),
           nml_a=('flif-v1-ett-ordctl', NML, 'dabcd397f', D1), nml_b=('flif-v1-ett-nml96b', NML, '486de068d', D2),
           nshuf_a=('flif-v1-ett-ordctl', NSHUF, 'dabcd397f', D1), nqu=('flif-v1-ett-nqu96', NQU, '486de068d', DSS))
STK = dict(ett=('flif-v1-ett-kd', '91e8bdc45'), mit=('flif-v1-mitbih-kd', '91e8bdc45'))
STM = dict(base=('flif-v1-mitbih-rd', POP, 'ebcf18399'), D=('flif-v1-mitbih-r1', WO, '546d16ba5'), nml=('flif-v1-mitbih-ctl', NML, 'c75bce3a9'),
           nshuf=('flif-v1-mitbih-ctl', NSHUF, 'c75bce3a9'), nqu=('flif-v1-mitbih-nqu', NQU, '486de068d'))


def sp(cond, pe='0', pt=False, kd=False, need=(), dss=DSS, val='0', ep='30', extra=None):
    return dict(cond=cond, pe=pe, pt=pt, kd=kd, need=tuple(need), dss=dss, val=val, ep=ep, extra=dict(extra or {}))


KDM = '{kd}'
ETT_NEW = {
    'flif-v1-ett-tauh': dict(ht=sp(POP, pt=True, need=('_nope_', HTM))),
    'flif-v1-ett-teps': dict(teps=sp(POP + '_tepsl', pt=True, need=('_nope_', HTM, '_tepslayer_'))),
    'flif-v1-ett-pe1': dict(F1=sp(POP, pe='1'), U1=sp(NQU, pe='1', need=('_nqu_',)), M1=sp(NML, pe='1', need=('_nomem_',))),
    'flif-v1-ett-pe1sf': dict(D1=sp(WO, pe='1')),
    'flif-v1-ett-kdabl': dict(kd_nml=sp(POP + '_kd_nml', kd=True, need=('_nope_', '_nomem_', KDM)),
                              kd_nshuf=sp(POP + '_kd_nshuf', kd=True, need=('_nope_', '_nshuf_', KDM)),
                              kd_ntrep=sp(POP + '_kd_ntrep', kd=True, need=('_nope_', '_ntrep4_', KDM)),
                              ntrep=sp(NTREP, need=('_nope_', '_ntrep4_'))),
    'flif-v1-ett-nshuf96b': dict(nshuf_b=sp(NSHUF, need=('_nope_', '_nshuf_'), dss=D2)),
}
R = ('_nromemd_',)
V1 = ('_nope_', '_nromemd_', '_mbval_')
MIT_NEW = {
    'flif-v1-mitbih-tauh': dict(ht=sp(POP, pt=True, need=('_nope_', HTM) + R)),
    'flif-v1-mitbih-teps': dict(teps=sp(POP + '_tepsl', pt=True, need=('_nope_', HTM, '_tepslayer_') + R)),
    'flif-v1-mitbih-rdo': dict(memr=sp('rd_pop_lif_memr', need=('_nope_', '_nromemr_')), spkd=sp('rd_pop_lif_spkd', need=('_nope_', '_nrospkd_'))),
    'flif-v1-mitbih-pe1': dict(F1=sp(POP, pe='1', need=R), U1=sp(NQU, pe='1', need=('_nqu_',) + R), M1=sp(NML, pe='1', need=('_nomem_',) + R)),
    'flif-v1-mitbih-pe1sf': dict(D1=sp(WO, pe='1')),
    'flif-v1-mitbih-kdabl': dict(kd_nml=sp(POP + '_kd_nml', kd=True, need=('_nope_', '_nomem_', KDM) + R),
                                 kd_nshuf=sp(POP + '_kd_nshuf', kd=True, need=('_nope_', '_nshuf_', KDM) + R),
                                 kd_ntrep=sp(POP + '_kd_ntrep', kd=True, need=('_nope_', '_ntrep4_', KDM) + R),
                                 ntrep=sp(NTREP, need=('_nope_', '_ntrep4_') + R)),
    'flif-v1-mitbih-tok': dict(b11=sp(POP, val='1', need=V1), n11=sp(NML, val='1', need=V1 + ('_nomem_',)),
                               u11=sp(NQU, val='1', need=V1 + ('_nqu_',)),
                               p8=sp(POP, val='1', need=V1, extra=dict(patch='8')),
                               asm=sp(POP, val='1', need=V1 + (ASMF,), extra=dict(patch='8', asm=ASMV)),
                               e90=sp(POP, val='1', need=V1 + ('_wu6_',), ep='90', extra=dict(patch='8', wu='6')),
                               lp=sp(POP, val='1', need=V1 + ('_lpad24_', '_ts4_', '_tp_'), extra=dict(patch='32', stride='4', lpad='24')),
                               lpn=sp(NML, val='1', need=V1 + ('_lpad24_', '_ts4_', '_tp_', '_nomem_'), extra=dict(patch='32', stride='4', lpad='24')),
                               lpu=sp(NQU, val='1', need=V1 + ('_lpad24_', '_ts4_', '_tp_', '_nqu_'), extra=dict(patch='32', stride='4', lpad='24'))),
}
MEXTRA = ('patch', 'stride', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm', 'lpad')
STSP = dict(base=sp(POP), D=sp(WO), nml=sp(NML), nshuf=sp(NSHUF), nqu=sp(NQU), kd=sp(KD, kd=True))   # stored rows as conditions
SEL = dict(ett=[], mit=[])


def mit_tag(x):
    """the runner's TG: COND_lr_v{VAL}_wdx{_w WU}{_p PATCH}{_s STRIDE}{_pt}{_kdw}{_asm}{_lp}{_e EPOCHS} (run_mitbih4.sh)"""
    e = x['extra']
    t = f"{x['cond']}_lr0.01_v{x['val']}_wdx" + (f"_w{e['wu']}" if 'wu' in e else '')
    t += (f"_p{e['patch']}" if 'patch' in e else '') + (f"_s{e['stride']}" if 'stride' in e else '')
    t += (HTM[:-1] if x['pt'] else '') + (f"_kdw{KDW['MITBIH']}" if x['kd'] else '')
    t += (f"_asm{e['asm']}" if 'asm' in e else '') + (f"_lp{e['lpad']}" if 'lpad' in e else '') + (f"_e{x['ep']}" if x['ep'] != '30' else '')
    return t


def need_of(s, ds):
    return tuple(m.replace(KDM, f'_kd{KDW[ds]}-r0-d0.1-wd1_') for m in s['need'])


def markers_ok(base, need, universe):
    b = base + '_'
    return all(m in b for m in need) and not any(m in b for m in universe if not any(m in n for n in need))


# ---------------------------------------------------------------- Codex implementation audit 2026-12-13 (P2-7 / P2-8 / P2-9)
KE = frozenset('exp ds pl cond seed mse mae val_loss_best n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ '
               'neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers '
               'kappa last_mse last_mae best_epoch_val_epochs params time_s seq_len drop wdx vpe hwd pe sha dir'.split())
KM = frozenset('exp cond dataset seed lr val overall_acc average_acc f1 precision sensitivity f1_0 f1_1 f1_2 f1_3 f1_4 acc0 acc1 acc2 '
               'acc3 acc4 neuron_lif_uJ neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_test '
               'syn_energy_uJ firing_rate epochs epochs_run lr_final params time_s pe wdx sha alpha aux dir'.split())
CDEF = dict(neo_tau_eps='none', neo_init='zero', neo_trep=0, token_lpad=0, attn_scale_mult=1.0, neo_query_u0=0, neo_kd_w=0.0,
            mitbih_val=False, lr_warmup=-1.0, token_step=0, neo_readout='spike', neo_memoryless=False, neo_shuffle=False, pop_taus='4,8,16,32')
HALF, MAN, _RAW = {}, {}, {}           # run folder -> {metric: half unit of the last printed digit}; run folder -> weight sha256; raw cache
FLAGS = []                             # rounding boundaries found while judging


def strict_raw(path):
    """every non-empty line a RESULT line of key=value tokens, non-empty parts, no repeated key (P2-8)"""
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


def scan_all(res, cls):
    for su in [G.GE] + [v[0] for v in STE.values()] + [STK['ett'][0]] + list(ETT_NEW):
        strict_raw(os.path.join(res, su, 'raw.txt'))
    for su in [G.GM] + [v[0] for v in STM.values()] + [STK['mit'][0]] + list(MIT_NEW):
        strict_raw(os.path.join(cls, su, 'raw.txt'))


OUTWARD = 1 + 1e-6   # Codex M1 P1 (2026-12-14): the half unit is widened by 1e-6 of itself (outward rounding) so that an exact end of
#                      the rounding interval is not lost to float error (F1 0.904999 / 0.900000 gave +0.49999999999998934 %p and
#                      'stable'); conservative: a reading whose interval end lies within 1e-6 of a half unit beyond a threshold is withheld


def half(sv):
    """half a unit of the last printed digit of a decimal string, widened outward by OUTWARD (Codex M1 P1)"""
    m = re.fullmatch(r'[-+]?(\d*)(?:\.(\d*))?(?:[eE]([-+]?\d+))?', sv)
    if not m:
        stop(f'not a decimal number: {sv}')
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2) or '')) * OUTWARD


def want_keys(task, x):
    if task == 'ett':
        return KE | ({'pt'} if x['pt'] else set()) | ({'kdw'} if x['kd'] else set())
    return (KM | ({'val_f1', 'val_tot_acc'} if x['val'] == '1' else set()) | set(x['extra']) | ({'pt'} if x['pt'] else set())
            | ({'kdw'} if x['kd'] else set()))


def ranges(task, d, where):
    def f(k):
        try:
            v = float(d[k])
        except (KeyError, ValueError):
            stop(f'{where}: {k}={d.get(k)} not a number')
        if not math.isfinite(v):
            stop(f'{where}: {k}={d[k]} not finite')
        return v
    for k in (('mse', 'mae', 'syn_energy_uJ') if task == 'ett' else ('syn_energy_uJ',)):
        if not f(k) > 0:
            stop(f'{where}: {k}={d[k]} outside (0, inf)')
    if task == 'mit':
        for k in ('f1', 'overall_acc') + (('val_f1',) if 'val_f1' in d else ()):
            if not 0 < f(k) <= 1:
                stop(f'{where}: {k}={d[k]} outside (0, 1]')
        if d.get('epochs_run') != d.get('epochs') or d.get('aux') != mit_aux(d.get('cond')) or d.get('alpha') != '0.5':
            stop(f'{where}: epochs_run {d.get("epochs_run")} / epochs {d.get("epochs")} / aux {d.get("aux")} / alpha {d.get("alpha")} '
                 f'(want equal / {mit_aux(d.get("cond"))} / 0.5)')
    else:
        be = d.get('best_epoch_val_epochs', '').split(':')
        if len(be) < 3 or not (be[0].isdigit() and be[2].isdigit() and 0 <= int(be[0]) <= int(be[2])):   # best:val:epochs[:a/b]
            stop(f'{where}: best_epoch_val_epochs {d.get("best_epoch_val_epochs")}')
    for k in ('rho_neo', 'rho_hippo'):
        try:
            v = float(d[k])
        except (KeyError, ValueError):
            continue
        if not 0 <= v <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')


def mit_aux(cond):
    """MIT-BIH runner loss weight AUX (passed as --alpha, RESULT aux=): run_mitbih4.sh keeps its default 0.1 (NSMT 0.9 CE + 0.1 MSE)
    for spkall_lif (Spikformer(DE)) and sets 0 for the rd_* conditions; the stored r1 rows hold the same. For spkall_lif the value is
    inert: the model has no time_block and train.py adds the aux term only if hasattr(model, 'time_block') (log 2026-11, line 10248),
    so its loss is cross entropy only."""
    return '0.1' if cond == WO else '0'


def expect_cfg(task, x, ds, seed):
    """the registered condition as model_state/config.pt must hold it"""
    c, e = x['cond'], x['extra']
    w = dict(model='myModel', seed=int(seed), ssa_pe=int(x['pe']))
    if c == WO:
        w.update(neo_neuron='sj_lif', neo_res='none', neo_readout='spike', neo_kd_w=0.0)
    elif c.startswith('rd_pop_lif'):
        w.update(neo_neuron='pop_lif', neo_res='ms', neo_init='zero',
                 neo_readout='memr' if c.startswith('rd_pop_lif_memr') else 'spkd' if c.startswith('rd_pop_lif_spkd') else 'memd',
                 pop_taus=HT if x['pt'] else '4,8,16,32', neo_tau_eps='layer' if '_tepsl' in c else 'none',
                 neo_query_u0=1 if '_nqu' in c else 0, neo_memoryless='_nml' in c, neo_shuffle='_nshuf' in c,
                 neo_trep=4 if '_ntrep' in c else 0, neo_kd_w=float(KDW[ds]) if x['kd'] else 0.0)
    else:
        stop(f'expect_cfg: no rule for condition {c}')
    if task == 'ett':
        w.update(data=ds, pred_len=720, seq_len=96, head_wd=10.0, head_dropout=0.1, patch_size=8, token_step=0, mitbih_val=False,
                 lr_warmup=-1.0)
    else:
        w.update(data_path='ECG', seq_len=187, epoch=int(x['ep']), patch_size=int(e.get('patch', 32)), token_step=int(e.get('stride', 0)),
                 token_lpad=int(e.get('lpad', 0)), attn_scale_mult=float(e.get('asm', 1.0)), lr_warmup=float(e.get('wu', -1.0)),
                 mitbih_val=(x['val'] == '1'), alpha=float(mit_aux(c)))
    return w


def cfg_diff(cfg, w):
    bad = {}
    for k, v in w.items():
        g = cfg.get(k, CDEF.get(k, '<absent>'))
        if isinstance(v, bool):
            good = isinstance(g, (bool, int)) and bool(g) == v
        elif isinstance(v, (int, float)):
            good = isinstance(g, (int, float)) and not isinstance(g, bool) and float(g) == float(v)
        else:
            good = g == v
        if not good:
            bad[k] = (g, v)
    return bad


def artifacts(task, p, w, where):
    ms = os.path.join(p, 'model_state')
    files = ('config.pt',) + (('checkpoint.pth', 'best+model.pt') if task == 'ett' else ('best+model.pt',))
    for f in files:
        q = os.path.join(ms, f)
        if os.path.islink(q) or not os.path.isfile(q) or os.path.getsize(q) == 0:
            stop(f'{where}: model_state/{f} missing, empty or a link')
    import torch
    cfg = torch.load(os.path.join(ms, 'config.pt'), map_location='cpu')
    if not isinstance(cfg, dict):
        stop(f'{where}: config.pt is not a dict')
    bad = cfg_diff(cfg, w)
    if bad:
        stop(f'{where}: config.pt differs from the registered condition: {bad}')
    MAN[p] = {f: hashlib.sha256(open(os.path.join(ms, f), 'rb').read()).hexdigest() for f in files[1:]}


def audit(task, root, sel):
    """sel: [(suite, spec, ds, seed, run folder)] of every selected row"""
    for su, x, ds, s, p in sel:
        where = f'{su} {x["cond"]} {ds} seed {s}'
        rs = [d for d in strict_raw(os.path.join(root, su, 'raw.txt')) if d.get('dir') == p]
        if len(rs) != 1:
            stop(f'{where}: {len(rs)} RESULT lines with this run folder')
        d = rs[0]
        got, want = set(d), want_keys(task, x)
        if got != want:
            stop(f'{where}: RESULT fields differ from the runner schema (missing {sorted(want - got)}, extra {sorted(got - want)})')
        ranges(task, d, where)
        HALF[p] = {k: half(d[k]) for k in ('mse', 'mae', 'f1', 'val_f1', 'syn_energy_uJ') if k in d}
        artifacts(task, p, expect_cfg(task, x, ds, s), where)


def flips(r, alt, labels, where):
    bad = [l for l in labels if any(a[l] != r[l] for a in alt)]
    r['rounding'] = 'stable' if not bad else 'rounding boundary: ' + ', '.join(bad) + ' flip within the output rounding (withheld)'
    if bad:
        FLAGS.append(f'{where}: {", ".join(bad)}')
    return r


def pert(X, sg, keys):
    out = {}
    for k, v in X.items():
        w = dict(v)
        h = HALF[v['dir']]
        for f in keys:
            if f in w and f in h:
                w[f] = float(w[f]) + sg * h[f]
        out[k] = w
    return out


def lgb(A, B):
    """rounding bound of 100 ln(MSE_A / MSE_B) per pair (first order)"""
    return [100 * (HALF[A[k]['dir']]['mse'] / A[k]['mse'] + HALF[B[k]['dir']]['mse'] / B[k]['mse']) * 1.001 for k in K4]


def difb(A, B, key='f1'):
    return [100 * (HALF[A[s]['dir']][key] + HALF[B[s]['dir']][key]) * 1.001 for s in SEEDS]


def addb(*bs):
    return [sum(t) for t in zip(*bs)]


# ---------------------------------------------------------------- loaders
def ett_match(d, s, ds):
    extra = ({'pt': HT} if s['pt'] else {}) | ({'kdw': KDW.get(ds)} if s['kd'] else {})
    if not (d.get('cond') == s['cond'] and d.get('pl') == '720' and d.get('hwd') == S.HWD and d.get('drop') == S.DROP
            and d.get('seq_len') == '96' and d.get('wdx') == '1' and d.get('vpe') == '4' and d.get('pe') == s['pe']):
        return False
    if any(k in d for k in OTHER if k not in extra) or ('kdw' in d and 'kdw' not in extra):
        return False
    return all(d.get(k) == v for k, v in extra.items())


def load_ett_new(res, suite, seen):
    specs = ETT_NEW[suite]
    out, shas = {k: {} for k in specs}, set()
    for d in rows(res, suite):
        ds, s = d.get('ds'), d.get('seed')
        where = f'{suite} {d.get("cond")} {ds} H{d.get("pl")} seed {s} pe {d.get("pe")}'
        FB.allfin(d, where)
        m = [k for k, x in specs.items() if ett_match(d, x, ds)]
        if len(m) != 1:
            stop(f'{where}: unexpected row ({len(m)} pre-registered conditions match: cond / H720 / recipe / pe / pt / kdw / override)')
        k, x = m[0], specs[m[0]]
        if ds not in x['dss'] or s not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if (ds, s) in out[k]:
            stop(f'{where}: duplicate row')
        p = d.get('dir', '')
        tag = x['cond'] + (HTM[:-1] if x['pt'] else '') + f'_hwd{S.HWD}' + (f'_kdw{KDW[ds]}' if x['kd'] else '')
        if (f'/{suite}/{ds}/p720/' not in p or f'+{tag}+seed{s}+' not in p or not p.endswith(f'_wdx_hwd{S.HWD}_vpe4')
                or not markers_ok(os.path.basename(p), need_of(x, ds), MKE)):
            stop(f'{where}: run folder outside the suite / without its tag {tag} / markers {need_of(x, ds)}: {p}')
        Q.folder(p, where, seen)
        v = num(d, where)
        v['sha'], v['rho_neo'] = d['sha'], d.get('rho_neo')
        out[k][(ds, s)] = v
        SEL['ett'].append((suite, x, ds, s, p))
        shas.add(d['sha'])
    for k, x in specs.items():
        want = {(ds, s) for ds in x['dss'] for s in SEEDS}
        if set(out[k]) != want:
            stop(f'{suite} {k}: {len(out[k])} / {len(want)} runs; missing {sorted(want - set(out[k]))[:6]}')
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    return out, shas.pop()


def load_ett_stored(res, key, seen):
    suite, cond, sha, dss = STE[key]
    for d in rows(res, suite):
        if d.get('cond') == cond and d.get('pl') == '720':
            FB.allfin(d, f'{suite} {cond} {d.get("ds")} seed {d.get("seed")}')
    out, s = Q.load_ett(res, suite, cond, '96', dss, seen, only=True)
    if s != sha:
        stop(f'{suite} {cond}: training sha {s} (want {sha})')
    return out


def cls_match(d, x):
    want = dict(cond=x['cond'], lr='0.01', dataset='MITBIH', wdx='1', alpha='0.5', aux=mit_aux(x['cond']), val=x['val'], pe=x['pe'], epochs=x['ep'],
                epochs_run=x['ep'])
    if any(d.get(k) != v for k, v in want.items()):
        return False
    extra = dict(x['extra']) | ({'pt': HT} if x['pt'] else {}) | ({'kdw': KDW['MITBIH']} if x['kd'] else {})
    return all(d.get(k) == extra.get(k) for k in MEXTRA)


def load_cls_new(cls, suite, seen):
    specs = MIT_NEW[suite]
    out, shas = {k: {} for k in specs}, set()
    for d in Q.parse_cls(os.path.join(cls, suite, 'raw.txt')):
        s = d.get('seed')
        where = f'{suite} {d.get("cond")} seed {s} pe {d.get("pe")} val {d.get("val")} patch {d.get("patch")}'
        FB.allfin(d, where)
        m = [k for k, x in specs.items() if cls_match(d, x)]
        if len(m) != 1:
            stop(f'{where}: unexpected row ({len(m)} pre-registered conditions match: cond / lr / val / pe / epochs / extra fields)')
        k, x = m[0], specs[m[0]]
        if s not in SEEDS:
            stop(f'{where}: unexpected seed')
        if s in out[k]:
            stop(f'{where}: duplicate seed')
        for f in ('f1',) + (('val_f1',) if x['val'] == '1' else ()):
            v = Q.fnum(d, f, where)
            if not 0 < v <= 1:
                stop(f'{where}: {f}={v} outside (0, 1]')
        if x['val'] != '1' and 'val_f1' in d:
            stop(f'{where}: val_f1 on a val=0 row')
        for f in ('overall_acc', 'syn_energy_uJ', 'rho_hippo') + tuple(f'acc{i}' for i in range(5)):
            Q.fnum(d, f, where)
        p = d.get('dir', '')
        if (f'/{suite}/MITBIH/' not in p or f'+{mit_tag(x)}+seed{s}+' not in p
                or not os.path.basename(p).startswith(f'seed{s}_') or not markers_ok(os.path.basename(p), need_of(x, 'MITBIH'), MKM)):
            stop(f'{where}: run folder outside the suite / without its tag {mit_tag(x)} / markers {need_of(x, "MITBIH")}: {p}')
        Q.folder(p, where, seen)
        out[k][s] = d
        SEL['mit'].append((suite, x, 'MITBIH', s, p))
        shas.add(d['sha'])
    for k in specs:
        if set(out[k]) != set(SEEDS):
            stop(f'{suite} {k}: seeds {sorted(out[k])} (want {list(SEEDS)})')
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    return out, shas.pop()


def load_cls_stored(cls, key, seen):
    suite, cond, sha = STM[key]
    out = Q.load_cls(cls, suite, cond, seen, only=True)
    for s_, d in out.items():
        FB.allfin(d, f'{suite} {cond} seed {s_}')
    shas = {d['sha'] for d in out.values()}
    if shas != {sha}:
        stop(f'{suite} {cond}: training sha {sorted(shas)} (want {sha})')
    return out


# ---------------------------------------------------------------- statistics
def cmp_ett(A, B, where='ETT'):
    r = Q.compare(A, B)
    K = ('mse', 'mae', 'syn_energy_uJ')
    return flips(r, [Q.compare(pert(A, sg, K), pert(B, -sg, K)) for sg in (1, -1)], ('verdict', 'bar'), where)


def lg(A, B):
    """per pair 100 ln(MSE_A / MSE_B), pairs K4"""
    return [100 * math.log(A[k]['mse'] / B[k]['mse']) for k in K4]


def _ive(x, pos, neg):
    m = st.mean(x)
    p, n = sum(v > 0 for v in x), sum(v < 0 for v in x)
    return m, p, n, (pos if (m >= 1 and p >= NEED) else neg if (m <= -1 and n >= NEED) else 'no clear interaction')


def inter_ett(x, pos='positive', neg='negative', b=None, where='ETT interaction'):
    m, p, n, v = _ive(x, pos, neg)
    per = {ds: st.mean(v_ for v_, k in zip(x, K4) if k[0] == ds) for ds in DSS}
    loo = {ds: st.mean(v_ for v_, k in zip(x, K4) if k[0] != ds) for ds in DSS}
    r = dict(mean=m, positive=p, negative=n, n=len(x), need=NEED, verdict=v, per_ds=per, leave_one_out=loo)
    if b is None:
        stop(f'{where}: no rounding bound')
    return flips(r, [dict(verdict=_ive([a + sg * c for a, c in zip(x, b)], pos, neg)[3]) for sg in (1, -1)], ('verdict',), where)


def vc(A, B, key='f1', where='MIT-BIH'):
    """the registered MIT-BIH comparison with its rounding check: F1 (or val_f1) and energy are moved independently by half their last
    printed digit, 4 corners (Codex M2 P1, 2026-12-14: the 2 joint corners moved F1 for A together with energy against A, so a bar that
    passes only with F1 for A and energy for A was missed; higher F1 and lower energy are both 'for A')"""
    r = _vc(A, B, key)
    alt = []
    for sf, se in itertools.product((1, -1), (1, -1)):
        a = pert(pert(A, sf, (key,)), se, ('syn_energy_uJ',))
        b = pert(pert(B, -sf, (key,)), -se, ('syn_energy_uJ',))
        alt.append(_vc(a, b, key))
    return flips(r, alt, ('verdict', 'bar'), where)


def _vc(A, B, key='f1'):
    """MIT-BIH A - B on `key` (f1 = test macro-F1, val_f1 = validation macro-F1), the registered rule; energy ratio of 3-run means"""
    d = [100 * (float(A[s][key]) - float(B[s][key])) for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= 2) else 'worse' if (m <= -0.5 and neg >= 2) else 'no clear difference'
    ex = st.mean(float(A[s]['syn_energy_uJ']) for s in SEEDS) / st.mean(float(B[s]['syn_energy_uJ']) for s in SEEDS)
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar='pass' if (m >= 0.1 and ex <= 1.5) else 'below', key=key)


def dif(A, B, key='f1'):
    return [100 * (float(A[s][key]) - float(B[s][key])) for s in SEEDS]


def _ivc(x, pos, neg):
    m = st.mean(x)
    p, n = sum(v > 0 for v in x), sum(v < 0 for v in x)
    return m, p, n, (pos if (m >= 0.5 and p >= 2) else neg if (m <= -0.5 and n >= 2) else 'no clear interaction')


def inter_cls(x, pos='positive', neg='negative', b=None, where='MIT-BIH interaction'):
    m, p, n, v = _ivc(x, pos, neg)
    r = dict(d=x, mean=m, positive=p, negative=n, verdict=v)
    if b is None:
        stop(f'{where}: no rounding bound')
    return flips(r, [dict(verdict=_ivc([a + sg * c for a, c in zip(x, b)], pos, neg)[3]) for sg in (1, -1)], ('verdict',), where)


def label5(neo0, gU, gF, I):
    """item 5 registered interpretation table (Codex audit A; revised after Codex implementation audit 2026-12-13 P1-2): neo0 = the
    Neocortex single effect (full vs Neocortex removed, both bias off), gU = the bias single effect (bias on vs off, Neocortex removed),
    gF = the bias effect with the Neocortex, I = interaction verdict of I_U = gain(removed) - gain(full). Verdicts 'better' = helps
    clearly. Rounding-boundary inputs are withheld by the caller."""
    both = neo0 == 'better' and gU == 'better'
    if I == 'positive':
        if both and gF != 'worse':
            return 'consistent with partially overlapping task benefits (each helps alone; the bias helps less when the Neocortex is present)'
        return (f'positive interaction without both single benefits (Neocortex alone: {neo0}; bias alone: {gU}): not identified as overlap '
                '(interference / optimisation)')
    if I == 'negative':
        if both:
            return 'negative interaction with both single benefits: super-additive (synergy), not overlap'
        return (f'negative interaction without both single benefits (Neocortex alone: {neo0}; bias alone: {gU}): the bias is relatively '
                'more useful or less harmful with the Neocortex; not synergy, not overlap')
    if both and gF == 'better':
        return 'both help, the bias helps in both paths, no clear interaction: complementary / additive'
    if gF != 'better' and gU != 'better':
        return 'no clear task benefit of the bias in either path: not identified in this setting (not "the same" or "both unneeded")'
    return 'mixed: see the single effects'


# ---------------------------------------------------------------- build
def build(res, cls, grid_only=False):
    for z in (SEL['ett'], SEL['mit'], FLAGS):
        z.clear()
    for z in (HALF, MAN, _RAW):
        z.clear()
    scan_all(res, cls)                                                 # P2-8: every raw.txt read here, strictly, before any parser
    g = G.gate(res, cls)
    seen = {}
    A = {k: load_ett_stored(res, k, seen) for k in STE}
    for k, (su, _, _, _) in STE.items():
        SEL['ett'] += [(su, STSP[k.split('_')[0]], ds, s, v['dir']) for (ds, s), v in A[k].items()]
    A['nml'] = Q.merge(A.pop('nml_a'), A.pop('nml_b'), 'ETT memoryless')
    kd, s0 = FB.load_new_ett(res, 'kd', seen)
    if s0 != STK['ett'][1]:
        stop(f'{STK["ett"][0]}: training sha {s0} (want {STK["ett"][1]})')
    SEL['ett'] += [(STK['ett'][0], STSP['kd'], ds, s, v['dir']) for (ds, s), v in kd.items()]
    A['kd'] = kd
    for su in ETT_NEW:
        o_, s_ = load_ett_new(res, su, seen)
        if s_ != g['sha']:
            stop(f'{su}: sha {s_} differs from the gate sha {g["sha"]}')
        A.update(o_)
    A['nshuf'] = Q.merge(A.pop('nshuf_a'), A.pop('nshuf_b'), 'ETT order control')
    C = {k: load_cls_stored(cls, k, seen) for k in STM}
    for k, (su, _, _) in STM.items():
        SEL['mit'] += [(su, STSP[k], 'MITBIH', s, d['dir']) for s, d in C[k].items()]
    kdm, s1 = FB.load_new_cls(cls, 'kd', seen)
    if s1 != STK['mit'][1]:
        stop(f'{STK["mit"][0]}: training sha {s1} (want {STK["mit"][1]})')
    SEL['mit'] += [(STK['mit'][0], STSP['kd'], 'MITBIH', s, d['dir']) for s, d in kdm.items()]
    C['kd'] = kdm
    for su in MIT_NEW:
        o_, s_ = load_cls_new(cls, su, seen)
        if s_ != g['sha']:
            stop(f'{su}: sha {s_} differs from the gate sha {g["sha"]}')
        C.update(o_)
    audit('ett', res, SEL['ett'])                                      # P2-7 / P2-9: schema, ranges, config.pt, weights, rounding units
    audit('mit', cls, SEL['mit'])
    if grid_only:
        return dict(grid='PASS', rows_ett=len(SEL['ett']), rows_mit=len(SEL['mit']), sha=g['sha'])
    o = dict(gate=g, sha=g['sha'], ett={}, mit={})
    # item 1
    o['ett']['item1'] = dict(tauh_base=cmp_ett(A['ht'], A['base'], 'ETT item1 tauh-base'), teps_tauh=cmp_ett(A['teps'], A['ht'], 'ETT item1 teps-tauh'),
                             teps_base=cmp_ett(A['teps'], A['base'], 'ETT item1 teps-base'))
    o['mit']['item1'] = dict(tauh_base=vc(C['ht'], C['base'], where='MIT item1 tauh-base'), teps_tauh=vc(C['teps'], C['ht'], where='MIT item1 teps-tauh'),
                             teps_base=vc(C['teps'], C['base'], where='MIT item1 teps-base'))
    # item 3
    r3 = dict(memr_memd=vc(C['memr'], C['base'], where='MIT item3 memr-memd'), spkd_memd=vc(C['spkd'], C['base'], where='MIT item3 spkd-memd'),
              spkd_memr=vc(C['spkd'], C['memr'], where='MIT item3 spkd-memr'))
    adopt = [k for k in ('memr_memd', 'spkd_memd') if r3[k]['bar'] == 'pass']
    held = [k for k in ('memr_memd', 'spkd_memd') if r3[k]['rounding'] != 'stable']
    r3['decision'] = ('withheld: a bar decision is at the rounding boundary (' + ', '.join(held) + ')' if held else
                      'keep the pre-reset membrane readout (no new readout passes the bar)' if not adopt else
                      'a new readout passes the bar: ' + ', '.join(adopt) + ' (adoption needs the user)')
    o['mit']['item3'] = r3
    # item 5
    e5 = {}
    for path, off, on in (('full', 'base', 'F1'), ('removed', 'nqu', 'U1'), ('memoryless', 'nml', 'M1'), ('Spikformer(DE)', 'D', 'D1')):
        e5[path] = dict(on_vs_off=cmp_ett(A[on], A[off], f'ETT item5 {path} PE on-off'), gain=[-x for x in lg(A[on], A[off])])
        e5[path]['gain_mean'] = st.mean(e5[path]['gain'])
    bF, bU, bM = lgb(A['F1'], A['base']), lgb(A['U1'], A['nqu']), lgb(A['M1'], A['nml'])
    e5['I_U'] = inter_ett([u - f for u, f in zip(e5['removed']['gain'], e5['full']['gain'])], b=addb(bU, bF), where='ETT item5 I_U')
    e5['I_M'] = inter_ett([u - f for u, f in zip(e5['memoryless']['gain'], e5['full']['gain'])], b=addb(bM, bF), where='ETT item5 I_M')
    e5['neo_at_pe0'] = cmp_ett(A['base'], A['nqu'], 'ETT item5 Neocortex at PE 0')
    e5['neo_at_pe1'] = cmp_ett(A['F1'], A['U1'], 'ETT item5 Neocortex at PE 1')
    e5['base_vs_D_pe1'] = cmp_ett(A['base'], A['D1'], 'ETT item5 base-D PE1')
    e5['F1_vs_D_pe1'] = cmp_ett(A['F1'], A['D1'], 'ETT item5 F1-D PE1')
    e5['label'] = label5(e5['neo_at_pe0']['verdict'], e5['removed']['on_vs_off']['verdict'], e5['full']['on_vs_off']['verdict'], e5['I_U']['verdict'])
    if any(e5[k]['rounding'] != 'stable' for k in ('neo_at_pe0', 'I_U')) or any(e5[k]['on_vs_off']['rounding'] != 'stable' for k in ('full', 'removed')):
        e5['label'] = 'withheld (an input of the table is at the rounding boundary): ' + e5['label']
    o['ett']['item5'] = e5
    m5 = {}
    for path, off, on in (('full', 'base', 'F1'), ('removed', 'nqu', 'U1'), ('memoryless', 'nml', 'M1'), ('Spikformer(DE)', 'D', 'D1')):
        m5[path] = dict(on_vs_off=vc(C[on], C[off], where=f'MIT item5 {path} PE on-off'), gain=dif(C[on], C[off]))
    cF, cU, cM = difb(C['F1'], C['base']), difb(C['U1'], C['nqu']), difb(C['M1'], C['nml'])
    m5['I_U'] = inter_cls([u - f for u, f in zip(m5['removed']['gain'], m5['full']['gain'])], b=addb(cU, cF), where='MIT item5 I_U')
    m5['I_M'] = inter_cls([u - f for u, f in zip(m5['memoryless']['gain'], m5['full']['gain'])], b=addb(cM, cF), where='MIT item5 I_M')
    m5['neo_at_pe0'] = vc(C['base'], C['nqu'], where='MIT item5 Neocortex at PE 0')
    m5['neo_at_pe1'] = vc(C['F1'], C['U1'], where='MIT item5 Neocortex at PE 1')
    m5['base_vs_D_pe1'] = vc(C['base'], C['D1'], where='MIT item5 base-D PE1')
    m5['F1_vs_D_pe1'] = vc(C['F1'], C['D1'], where='MIT item5 F1-D PE1')
    m5['label'] = label5(m5['neo_at_pe0']['verdict'], m5['removed']['on_vs_off']['verdict'], m5['full']['on_vs_off']['verdict'], m5['I_U']['verdict'])
    if any(m5[k]['rounding'] != 'stable' for k in ('neo_at_pe0', 'I_U')) or any(m5[k]['on_vs_off']['rounding'] != 'stable' for k in ('full', 'removed')):
        m5['label'] = 'withheld (an input of the table is at the rounding boundary): ' + m5['label']
    o['mit']['item5'] = m5
    # item 6 (val_f1)
    V = 'val_f1'
    m6 = dict(drop=vc(C['p8'], C['b11'], V, where='MIT item6 drop'))
    m6['drop_holds'] = m6['drop']['verdict'] == 'worse'

    def partial(X, P8, B0, hx=0., hp=0., hb=0.):
        """registered partial-recovery rule on val_f1 (fractions moved by hx / hp / hb before the %p differences)"""
        num_ = [100 * ((float(X[s][V]) + hx) - (float(P8[s][V]) + hp)) for s in SEEDS]
        den_ = [100 * ((float(B0[s][V]) + hb) - (float(P8[s][V]) + hp)) for s in SEEDS]
        rp_ = (st.mean(num_) / st.mean(den_)) if st.mean(den_) > 0 else None
        return num_, den_, rp_, bool(m6['drop_holds'] and rp_ is not None and rp_ >= 0.5 and st.mean(num_) >= 0.5 and sum(v > 0 for v in num_) >= 2)
    den = dif(C['b11'], C['p8'], V)
    m6['den'] = den
    rec = {}
    for x in ('lp', 'asm', 'e90'):
        num_, _, rp, part = partial(C[x], C['p8'], C['b11'])
        hx = max(HALF[C[x][s]['dir']][V] for s in SEEDS); hp = max(HALF[C['p8'][s]['dir']][V] for s in SEEDS)
        hb = max(HALF[C['b11'][s]['dir']][V] for s in SEEDS)
        corners = [partial(C[x], C['p8'], C['b11'], a * hx, b * hp, c * hb)[3] for a, b, c in itertools.product((1, -1), repeat=3)]
        rs = [(n_ / d_) if d_ > 0 else None for n_, d_ in zip(num_, den)]
        rec[x] = dict(x_minus_p8=num_, mean=st.mean(num_), r_pooled=rp, r_seed=rs, partial_recovery=part,
                      vs_base=vc(C[x], C['b11'], V, where=f'MIT item6 {x}-base'), vs_p8=vc(C[x], C['p8'], V, where=f'MIT item6 {x}-p8'),
                      rounding=('stable' if all(cn == part for cn in corners) else 'rounding boundary: partial recovery flips (withheld)'),
                      status=('withheld (the patch-8 drop is not clear on this split)' if not m6['drop_holds'] else
                              'partial recovery' if part else 'no partial recovery'))
        if rec[x]['rounding'] != 'stable':
            FLAGS.append(f'MIT item6 {x}: partial recovery')
            rec[x]['status'] = 'withheld (rounding boundary): ' + rec[x]['status']
    m6['recovery'] = rec
    cand = [x for x in rec if rec[x]['partial_recovery'] and rec[x]['rounding'] == 'stable']
    m6['retrain'] = (max(cand, key=lambda x: st.mean(float(C[x][s][V]) for s in SEEDS)) if cand and m6['drop']['rounding'] == 'stable' else None)
    gp = dict(nml46=('lp', 'lpn'), nqu46=('lp', 'lpu'), nml11=('b11', 'n11'), nqu11=('b11', 'u11'))
    gaps = {k: dif(C[a], C[b], V) for k, (a, b) in gp.items()}
    gb = {k: difb(C[a], C[b], V) for k, (a, b) in gp.items()}
    m6['gaps'] = {k: inter_cls(v, 'contribution visible', 'control higher', b=gb[k], where=f'MIT item6 gap {k}') for k, v in gaps.items()}
    m6['gap_verdicts'] = {k: vc(C[a], C[b], V, where=f'MIT item6 {k}') for k, (a, b) in gp.items()}
    m6['I_nml'] = inter_cls([a - b for a, b in zip(gaps['nml46'], gaps['nml11'])], 'larger at 46 anchors', 'smaller at 46 anchors',
                            b=addb(gb['nml46'], gb['nml11']), where='MIT item6 I_nml')
    m6['I_nqu'] = inter_cls([a - b for a, b in zip(gaps['nqu46'], gaps['nqu11'])], 'larger at 46 anchors', 'smaller at 46 anchors',
                            b=addb(gb['nqu46'], gb['nqu11']), where='MIT item6 I_nqu')
    o['mit']['item6'] = m6
    # item 7
    e7, m7 = {}, {}
    for c, bk, kk in (('order', 'nshuf', 'kd_nshuf'), ('memory', 'nml', 'kd_nml'), ('T=N', 'ntrep', 'kd_ntrep'), ('Neocortex', 'nqu', 'nqu')):
        gb_, gk_ = lg(A['base'], A[bk]), lg(A['kd'], A[kk])
        e7[c] = dict(base_gap=cmp_ett(A['base'], A[bk], f'ETT item7 {c} base gap'), kd_gap=cmp_ett(A['kd'], A[kk], f'ETT item7 {c} kd gap'),
                     I=inter_ett([a - b for a, b in zip(gk_, gb_)], 'kd gap smaller', 'kd gap larger',
                                 b=addb(lgb(A['kd'], A[kk]), lgb(A['base'], A[bk])), where=f'ETT item7 {c} I'))
        db, dk = dif(C['base'], C[bk]), dif(C['kd'], C[kk])
        m7[c] = dict(base_gap=vc(C['base'], C[bk], where=f'MIT item7 {c} base gap'), kd_gap=vc(C['kd'], C[kk], where=f'MIT item7 {c} kd gap'),
                     I=inter_cls([a - b for a, b in zip(dk, db)], 'kd gap larger', 'kd gap smaller',
                                 b=addb(difb(C['kd'], C[kk]), difb(C['base'], C[bk])), where=f'MIT item7 {c} I'))
    e7['Neocortex']['note'] = m7['Neocortex']['note'] = 'same control on both sides: I = kd - base (not an independent vote)'
    e7['kd_vs_base'] = cmp_ett(A['kd'], A['base'], 'ETT item7 kd-base')
    m7['kd_vs_base'] = vc(C['kd'], C['base'], where='MIT item7 kd-base')
    pe, pm = e7['order']['I']['verdict'], m7['order']['I']['verdict']
    keep = (pe == 'kd gap larger' and pm != 'kd gap smaller') or (pm == 'kd gap larger' and pe != 'kd gap smaller')
    hold = e7['order']['I']['rounding'] != 'stable' or m7['order']['I']['rounding'] != 'stable'
    o['item7'] = dict(performance=('not adopted (stored: ETT ' + e7['kd_vs_base']['verdict'] + f', bar {e7["kd_vs_base"]["bar"]}; MIT-BIH '
                                   + m7['kd_vs_base']['verdict'] + f', bar {m7["kd_vs_base"]["bar"]})'
                                   if not (e7['kd_vs_base']['bar'] == 'pass' and m7['kd_vs_base']['bar'] == 'pass') else 'bar passed on both tasks'),
                      mechanistic=('withheld (the order interaction is at the rounding boundary)' if hold else
                                   'candidate mechanistic variant (primary order interaction: kd gap larger; the registered post-pool '
                                   'diagnostics decide, the interaction alone does not keep it)' if keep else
                                   'not a mechanistic-variant candidate'))
    o['ett']['item7'], o['mit']['item7'] = e7, m7
    o['rounding_boundaries'] = list(FLAGS)
    o['weights_sha256'] = dict(MAN)
    # cells
    o['ett']['cells'] = {k: {f'{ds} {s}': dict(mse=v[(ds, s)]['mse'], mae=v[(ds, s)]['mae'], e=v[(ds, s)]['syn_energy_uJ'],
                                               be=v[(ds, s)]['best_epoch'], rho_neo=v[(ds, s)].get('rho_neo')) for ds, s in v} for k, v in A.items()}
    o['mit']['cells'] = {k: {s: dict(f1=float(v[s]['f1']) if 'val_f1' not in v[s] else None, val_f1=v[s].get('val_f1'),
                                     e=float(v[s]['syn_energy_uJ']), rho_neo=v[s].get('rho_neo'), rho_hippo=float(v[s]['rho_hippo']),
                                     f1_class=([v[s].get(f'f1_{i}') for i in range(5)] if 'val_f1' not in v[s] else None),
                                     params=v[s].get('params'), time_s=v[s].get('time_s')) for s in SEEDS} for k, v in C.items()}
    return o


# ---------------------------------------------------------------- report
def crow(name, c):
    return (f'| {name} | {c["R"]:+.3f} % | {c["lower"]} / {c["n"]} | {c["verdict"]}{rb(c)} | {c["margin"][0]:+.6f} / {c["margin"][1]:+.6f} | '
            f'{c["energy_x"]:.3f}x | {c["bar"]} | ' + ' / '.join(f'{c["per_ds_R"][ds]:+.2f}' for ds in DSS) + ' |')


def rb(c):
    return '' if c.get('rounding', 'stable') == 'stable' else ' [rounding boundary: withheld]'


def mrow(name, c):
    return (f'| {name} | ' + ' / '.join(f'{v:+.2f}' for v in c['d']) + f' | {c["mean_d"]:+.2f} | {c["verdict"]}{rb(c)} | {c["energy_x"]:.3f}x | '
            f'{c["bar"]} |')


def irow(name, c):
    if 'per_ds' in c:
        return (f'| {name} | {c["mean"]:+.3f} | {c["positive"]} + / {c["negative"]} - of {c["n"]} | {c["verdict"]}{rb(c)} | '
                + ' / '.join(f'{c["per_ds"][ds]:+.2f}' for ds in DSS) + ' | ' + ' / '.join(f'{c["leave_one_out"][ds]:+.2f}' for ds in DSS) + ' |')
    return f'| {name} | ' + ' / '.join(f'{v:+.2f}' for v in c['d']) + f' | {c["mean"]:+.2f} | {c["verdict"]}{rb(c)} |'


def markdown(o):
    E, M = o['ett'], o['mit']
    H_E = ['| comparison | R | lower | verdict | margin MSE / MAE | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |', '|---|---|---|---|---|---|---|---|']
    H_M = ['| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    H_IE = ['| interaction (100 ln MSE ratio) | mean | signs | verdict | per dataset h1 / h2 / m1 / m2 | leave-one-out h1 / h2 / m1 / m2 |',
            '|---|---|---|---|---|---|']
    H_IM = ['| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |', '|---|---|---|---|']
    L = ['# qa13: items 1 (time constants), 3 (readouts), 5 (Neocortex x position bias), 6 (MIT-BIH tokens), 7 (idea B ablations)', '',
         f'gate PASS (2 runs, sha {o["gate"]["sha"]}): ' + ', '.join(f'{k} {v["fields"]} fields' for k, v in o['gate'].items() if k != 'sha'), '',
         '## item 1 — branch time constants 2 / 4 / 8 / 16 (tauh) and + learnable offsets (teps)', '', '### ETT', ''] + H_E
    for k, n in (('tauh_base', 'tauh - base'), ('teps_tauh', 'teps - tauh'), ('teps_base', 'teps - base (report / bar)')):
        L.append(crow(n, E['item1'][k]))
    L += ['', '### MIT-BIH', ''] + H_M
    for k, n in (('tauh_base', 'tauh - base'), ('teps_tauh', 'teps - tauh'), ('teps_base', 'teps - base (report / bar)')):
        L.append(mrow(n, M['item1'][k]))
    L += ['', '## item 3 — MIT-BIH readouts through BatchNorm only (vs the stored pre-reset membrane)', ''] + H_M
    for k, n in (('memr_memd', 'post-reset membrane - pre-reset'), ('spkd_memd', 'spike - pre-reset'), ('spkd_memr', 'spike - post-reset (report)')):
        L.append(mrow(n, M['item3'][k]))
    L += ['', f'decision: {M["item3"]["decision"]}', '', '## item 5 — Neocortex path x relative position bias', '', '### ETT (bias on - off per path)', ''] + H_E
    for p in ('full', 'removed', 'memoryless', 'Spikformer(DE)'):
        L.append(crow(f'{p}: PE=1 - PE=0', E['item5'][p]['on_vs_off']))
    for k, n in (('neo_at_pe0', 'Neocortex effect at PE=0 (base - removed)'), ('neo_at_pe1', 'Neocortex effect at PE=1'),
                 ('base_vs_D_pe1', 'base (no bias) - Spikformer(DE) PE=1'), ('F1_vs_D_pe1', 'base PE=1 - Spikformer(DE) PE=1')):
        L.append(crow(n, E['item5'][k]))
    L += [''] + H_IE + [irow('I_U = gain(removed) - gain(full)', E['item5']['I_U']), irow('I_M = gain(memoryless) - gain(full)', E['item5']['I_M']),
                        '', f'label: {E["item5"]["label"]}', '', '### MIT-BIH', ''] + H_M
    for p in ('full', 'removed', 'memoryless', 'Spikformer(DE)'):
        L.append(mrow(f'{p}: PE=1 - PE=0', M['item5'][p]['on_vs_off']))
    for k, n in (('neo_at_pe0', 'Neocortex effect at PE=0 (base - removed)'), ('neo_at_pe1', 'Neocortex effect at PE=1'),
                 ('base_vs_D_pe1', 'base (no bias) - Spikformer(DE) PE=1'), ('F1_vs_D_pe1', 'base PE=1 - Spikformer(DE) PE=1')):
        L.append(mrow(n, M['item5'][k]))
    L += [''] + H_IM + [irow('I_U', M['item5']['I_U']), irow('I_M', M['item5']['I_M']), '', f'label: {M["item5"]["label"]}', '',
                        '## item 6 — MIT-BIH token count (validation macro-F1, fold 0; test columns not read)', '']
    m6 = M['item6']
    L += H_M + [mrow('patch 8 (46 tokens) - base (11): the drop', m6['drop'])]
    for x, n in (('lp', '46 anchors, 32-sample context'), ('asm', 'patch 8 + attention scale x 11/46'), ('e90', 'patch 8, 90 epochs')):
        r = m6['recovery'][x]
        L.append(mrow(f'{n} - patch 8', r['vs_p8']))
        L.append(mrow(f'{n} - base', r['vs_base']))
    L += ['', '| intervention | X - patch 8 mean | r_pooled | r per seed | status |', '|---|---|---|---|---|']
    for x in ('lp', 'asm', 'e90'):
        r = m6['recovery'][x]
        L.append(f'| {x} | {r["mean"]:+.2f} | ' + ('n/a' if r['r_pooled'] is None else f'{r["r_pooled"]:.3f}') + ' | '
                 + ' / '.join('n/a' if v is None else f'{v:.2f}' for v in r['r_seed']) + f' | {r["status"]} |')
    L += ['', f'retrain at VAL=0 (later stage): {m6["retrain"] or "none (no partial recovery)"}', ''] + H_M
    for k, n in (('nml46', '46 anchors: model - memoryless'), ('nqu46', '46 anchors: model - Neocortex removed'),
                 ('nml11', '11 tokens: model - memoryless'), ('nqu11', '11 tokens: model - Neocortex removed')):
        L.append(mrow(n, m6['gap_verdicts'][k]))
    L += [''] + H_IM + [irow('gap(memoryless) 46 - 11', m6['I_nml']), irow('gap(Neocortex removed) 46 - 11', m6['I_nqu']), '',
                        '## item 7 — idea B ablations (gap = model vs its ablation; interaction = kd gap - base gap)', '',
                        f'performance: {o["item7"]["performance"]}; {o["item7"]["mechanistic"]}', '', '### ETT', ''] + H_E
    for c in ('order', 'memory', 'T=N', 'Neocortex'):
        L.append(crow(f'{c}: base - ablation', E['item7'][c]['base_gap']))
        L.append(crow(f'{c}: kd - ablation', E['item7'][c]['kd_gap']))
    L.append(crow('kd - base (stored)', E['item7']['kd_vs_base']))
    L += [''] + H_IE + [irow(f'{c}' + (' (primary)' if c == 'order' else ' (= kd - base)' if c == 'Neocortex' else ''), E['item7'][c]['I'])
                        for c in ('order', 'memory', 'T=N', 'Neocortex')]
    L += ['', '### MIT-BIH', ''] + H_M
    for c in ('order', 'memory', 'T=N', 'Neocortex'):
        L.append(mrow(f'{c}: base - ablation', M['item7'][c]['base_gap']))
        L.append(mrow(f'{c}: kd - ablation', M['item7'][c]['kd_gap']))
    L.append(mrow('kd - base (stored)', M['item7']['kd_vs_base']))
    L += [''] + H_IM + [irow(f'{c}' + (' (primary)' if c == 'order' else ' (= kd - base)' if c == 'Neocortex' else ''), M['item7'][c]['I'])
                        for c in ('order', 'memory', 'T=N', 'Neocortex')]
    L += ['', '## MIT-BIH cells (macro-F1 % test, or validation for the item-6 runs; energy uJ; rho_neo)', '',
          '| model | F1 42 / 7 / 2026 | energy | rho_neo |', '|---|---|---|---|']
    for k, c in M['cells'].items():
        f = [c[s]['f1'] if c[s]['f1'] is not None else float(c[s]['val_f1']) for s in SEEDS]
        L.append(f'| {k}{" (val)" if c["42"]["f1"] is None else ""} | ' + ' / '.join(f'{100 * v:.2f}' for v in f) + ' | '
                 + ' / '.join(f'{c[s]["e"]:.2f}' for s in SEEDS) + ' | ' + ' / '.join(str(c[s]['rho_neo']) for s in SEEDS) + ' |')
    L += ['', '## rounding boundaries (Codex audit 12-13 P2-9: labels that flip when each printed value moves by half its last digit)', '']
    L += [f'- {f}' for f in o.get('rounding_boundaries', [])] or ['- none']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--grid-only', action='store_true', help='load and audit every row, no readings (the driver, before ALL DONE)')
    a = ap.parse_args()
    if a.grid_only:
        r = build(a.res, a.cls, grid_only=True)
        print(f"GRID PASS: {r['rows_ett']} ETT rows, {r['rows_mit']} MIT-BIH rows audited (schema, ranges, config.pt, weights), sha {r['sha']}")
        return 0
    o = build(a.res, a.cls)
    out = a.out or a.res
    open(os.path.join(out, 'flif-v1-qa13-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(out, 'flif-v1-qa13-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    sys.exit(main())
