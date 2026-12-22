"""MODI 2026-12-23 (qa28 X+; revised after the Codex plan audit AY): checks of the generator, the pair construction, the analytic
references (incl. the R2 conversion thresholds and NEG_ROTP), the cue-path masks (no-leak, value-blind query), the protocol arithmetic
(the AY P1-2 / P1-3 / P1-4 counterexamples) and the label rules. Uses the PILOT data seed 9 only (the registered data seed 1 is not
evaluated here) and randomly initialised models. Optional --ckpt: the pilot checkpoints (legacy configs without the mask record,
loaded with legacy_ok), gates only on 64 pairs; the protocol readings are computed inside eval_ckpt but not printed.
Prints PASS / FAIL per check and 'ALL PASS' at the end; exit 1 on any failure.
usage (classification folder): python -B test_xplus.py [--ckpt <pilot run dir>,<...>]
"""
import argparse
import sys

import numpy as np
import torch

import xplus_data as XD
import xplus_eval as XE

RES = []


def ok(name, cond, info=''):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)


def build(cond, dev):
    from config import parse_arguments
    from load_model import LOAD_MODEL
    argv = ('--model myModel --seed 99 --gating attn --attn SSA -nd 0 -e 1 --num_channels 1 -bs 256 -lr 0.01 --max_lr 0.005 -emb 128 '
            '-nh 8 --mlp_ratios 1 --layers 1 --keep_ratio 0.15 --time_layers 2 --alpha 0 --patch_size 32 --no-bias --scheduler cosine '
            '--data XPLUS --seq_len 256 --num_classes 4 --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn '
            '--hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --ssa_pe 0 --wd_exclude_1d 1 '
            '--token_step 32 --head_pool last').split()
    argv += {'F': [], 'M': ['--neo_memoryless'], 'L': ['--neo_late_fuse', '1']}[cond]
    old = sys.argv
    sys.argv = ['x'] + argv
    try:
        a = parse_arguments()
    finally:
        sys.argv = old
    a.device = dev
    torch.manual_seed(5)
    m = LOAD_MODEL['myModel'](a, True).to(dev)
    with torch.no_grad():                     # random init is silent in eval mode (std 0.02 weights, BN running stats 0 / 1): scale
        for mod in m.modules():               # every Linear by 25 so the hippocampus fires and the leak checks are not vacuous
            if isinstance(mod, torch.nn.Linear):
                mod.weight.mul_(25.)
    m.eval()
    m.train_mode = 'testing'
    return m


def gen_checks():
    d = XD.make(512, 9, 'test', pairs=True)
    T = d['tok']
    a, b = T[0::2], T[1::2]
    dif = (a != b)
    only = np.zeros_like(dif[0])
    only[XD.CUE_POS, XD.KEY] = True
    ok('pair: members differ only in the cue key part', (dif & ~only).sum() == 0 and dif[:, XD.CUE_POS, XD.KEY].any(1).all())
    K, V = XD.vocab()
    ok('pair: member 0 cues s_a, member 1 cues s_b (cue key = pattern + the same noise)',
       np.allclose(a[:, 0, XD.KEY] - K[d['s_a'][0::2]], b[:, 0, XD.KEY] - K[d['s_b'][0::2]], atol=1e-5))
    ok('pair: labels y = v_a / v_b and correct slots swap', (d['y'][0::2] == d['v_a'][0::2]).all() and (d['y'][1::2] == d['v_b'][1::2]).all()
       and (d['pos_ok'][0::2] == d['pos_bad'][1::2]).all() and (d['pos_ok'][0::2] != d['pos_ok'][1::2]).all())
    ok('x = flattened tokens (patch = step = 32 cut)', np.array_equal(XD.tokens_of_x(d['x']), T))
    ok('sample cue-blind ceiling = 1 - n_pairs_diff / (2 n_pairs) (AY P2-3)',
       XD.sample_ceiling(d) == 1. - float((d['v_a'][0::2] != d['v_b'][0::2]).sum()) / len(d['y']), f'{XD.sample_ceiling(d):.6f}')
    tr = XD.make(32768, 9, 'train')
    n = len(tr['y'])
    cnt = np.bincount(tr['pos_ok'], minlength=7)[1:]
    ok('random: correct slot uniform over 6 slots', abs(cnt / n - 1 / 6).max() < 0.01, f'{np.round(cnt / n, 4).tolist()}')
    ok('random: labels balanced', abs(np.bincount(tr['y']) / n - 0.25).max() < 0.01)
    ok('random: cue choice balanced', abs(tr['cue'].mean() - 0.5) < 0.01)

    def best_map(f):
        acc = 0
        for u in np.unique(f):
            acc += np.bincount(tr['y'][f == u], minlength=4).max()
        return acc / n
    first_val = np.where(tr['slot_a'] < tr['slot_b'], tr['v_a'], tr['v_b'])
    sc = dict(cue_symbol=best_map(np.where(tr['cue'] == 0, tr['s_a'], tr['s_b'])), correct_slot=best_map(tr['pos_ok']),
              first_candidate=float((first_val == tr['y']).mean()))
    ok('no shortcut: cue symbol / correct slot alone <= 0.27, first-candidate rule <= 0.65', sc['cue_symbol'] <= 0.27 and
       sc['correct_slot'] <= 0.27 and sc['first_candidate'] <= 0.65, str({k: round(v, 4) for k, v in sc.items()}))
    S = {k: XD.make(64, 9, k) for k in ('train', 'val', 'test')}        # AY P2-8: same-size draws of the three splits
    ok('splits: same-size draws of train / val / test all differ (inputs and labels)',
       all(not np.array_equal(S[p]['x'], S[q]['x']) and not np.array_equal(S[p]['s_a'], S[q]['s_a'])
           for p, q in (('train', 'val'), ('train', 'test'), ('val', 'test'))))
    ok('splits: data seeds 9 and 1 give different draws (no draw of seed 1 is evaluated)',
       not np.array_equal(XD.make(64, 9, 'test')['x'], XD.make(64, 1, 'test')['x']))
    ok('deterministic', np.array_equal(XD.make(64, 9, 'train')['x'], XD.make(64, 9, 'train')['x']))


def r2(o):
    return XE.r2_of(o)


def fmt(x):
    return 'None' if x is None else f'{x:.4f}'


def analytic_checks():
    an = XE.analytic(9, 2048)
    r = an['refs']
    ok('analytic POS solves the task (acc >= 0.95, pair acc >= 0.90; now a registered gate)', r['POS']['acc0'] >= 0.95 and
       r['POS']['pair_acc'] >= 0.90, f"acc {r['POS']['acc0']:.4f} pair {r['POS']['pair_acc']:.4f}")
    for k, v in XE.REFS_WANT.items():
        o = r[k]
        ok(f'analytic {k} label = {v}', o['label'] == v,
           f"(got {o['label']}; fG {fmt(o['nc']['fG'])} / rand {fmt(o['rand']['fG'])}, fS {fmt(o['nc']['fS'])} / {fmt(o['rand']['fS'])}, "
           f"conv {fmt(o['nc']['conv'])} / {fmt(o['rand']['conv'])} on {o['n_conv_pairs']} pairs, conv_both {fmt(o['nc']['conv_both'])}, "
           f"agreement {fmt(o['nc']['agreement'])} / {fmt(o['rand']['agreement'])}, joint3 {fmt(o['nc']['joint3'])} / "
           f"{fmt(o['rand']['joint3'])}, joint_conv {fmt(o['nc']['joint_conv'])}, f_new_up {fmt(o['nc']['f_new_up'])}, acc {o['acc0']:.4f}, "
           f"pair {o['pair_acc']:.4f}; abs {o['label_abs']}; v1 {o['label_v1']}; v2 {o['label_v2']})")
    # AY P1-3 decision: R2 = conversion; its thresholds (>= 0.50, - rand >= 0.20) checked on the pilot data only
    ok('R2 conversion thresholds: POS passes R2', r2(r['POS']))
    nd2 = r['POS']['n_diff'] // 2
    ok('R2 coverage separates: POS covers >= 0.5 of the hetero-value pairs, NEG_ROT / NEG_ROTP < 0.1',
       r['POS']['n_conv_pairs'] >= 0.5 * nd2 and r['NEG_ROT']['n_conv_pairs'] < 0.1 * nd2 and r['NEG_ROTP']['n_conv_pairs'] < 0.1 * nd2,
       f"{r['POS']['n_conv_pairs']} / {r['NEG_ROT']['n_conv_pairs']} / {r['NEG_ROTP']['n_conv_pairs']} of {nd2}")
    for k in ('NEG_ROT', 'NEG_ROTP', 'NEG_ANTI', 'NEG_BLIND'):
        ok(f'R2 conversion thresholds: {k} fails R2', not r2(r[k]))
    ok('analytic protocol valid (labels + POS gate)', an['protocol_valid'])
    ok('analytic: v1 label of POS is not detected (the disclosed v1 failure reproduces)', r['POS']['label_v1'] == 'not detected')
    ok('analytic: abs label of NEG_BLIND is no change (abs zero counts, AY P1-4)', r['NEG_BLIND']['label_abs'] == 'no change (abs)')
    return an


def toy(q0, q1, z_of, z0, vo, vn, po, pn):
    """one head, one step, 8 keys = the unit vectors (s_j = q_j, gamma = 1)"""
    E = q0.shape[0]
    K = torch.eye(8, dtype=torch.float64).expand(1, E, 1, 8, 8).clone()
    return XE.protocol(q0[:, None], q1[:, None], K, 1.0, np.array(po), np.array(pn), np.array(vo), np.array(vn),
                       lambda c, qc: z_of(c, qc), z0, f32=False, tag='toy')


def protocol_unit():
    # AY P1-2 counterexample: event 0 old 6 -> 2, new 1 -> 0, non-candidate mean 4 -> 2: Delta +3, G +1, but s[new] fell.
    qa = torch.tensor([14., 6, 1, 4, 4, 4, 4, 4], dtype=torch.float64)      # |qa|^2 = 313 = |qb|^2 (the cue column only equalises norms)
    qb = torch.tensor([17., 2, 0, 2, 2, 2, 2, 2], dtype=torch.float64)
    q0, q1 = torch.stack([qa, qb]), torch.stack([qb, qa])
    zc = lambda c, qc: torch.zeros(2, 4, dtype=torch.float64)          # noqa: E731
    o = toy(q0, q1, zc, zc('orig', q0), [0, 1], [1, 0], [1, 2], [2, 1])
    nc = o['nc']
    ok('protocol (AY P1-2): Delta > 0 and G > 0 on both events, s[new] fell on one -> fS 1, fG 1, joint3 0.5, f_new_up 0.5',
       nc['fS'] == 1. and nc['fG'] == 1. and nc['joint3'] == 0.5 and nc['f_new_up'] == 0.5,
       f"fS {nc['fS']} fG {nc['fG']} joint3 {nc['joint3']} f_new_up {nc['f_new_up']}")
    ok('protocol: per-event score changes stored as means (d_new +1.5, d_old -1.5, d_oth 0; events (-1, +4), (-4, +1), (-2, +2))',
       abs(nc['mean_d_new'] - 1.5) < 1e-12 and abs(nc['mean_d_old'] + 1.5) < 1e-12 and abs(nc['mean_d_oth']) < 1e-12)
    ok('protocol: per-head fractions are arrays (AY P2-9)', isinstance(nc['fG_head'], list) and len(nc['fG_head']) == 1)
    # AY P1-3: prediction 2 before and after (v_old 1 -> v_new 2): agreement counts it, conversion excludes it (original wrong)
    q0, q1 = torch.stack([qa, qa]), torch.stack([qa, qa])
    z2 = torch.zeros(2, 4, dtype=torch.float64)
    z2[:, 2] = 1.
    o = toy(q0, q1, lambda c, qc: z2.clone(), z2.clone(), [1, 2], [2, 1], [1, 2], [2, 1])
    ok('protocol (AY P1-3): unchanged prediction 2 -> agreement 0.5, conversion set empty, conv undefined',
       o['nc']['agreement'] == 0.5 and o['n_conv_pairs'] == 0 and o['nc']['conv'] is None and o['rand']['conv'] is None,
       f"agreement {o['nc']['agreement']} n_conv_pairs {o['n_conv_pairs']}")
    # conversion on a set where both members were right: pair 0 converts in one direction, pair 1 in both
    q0 = torch.stack([qa, qb, qa, qb])
    q1 = torch.stack([qb, qa, qb, qa])
    z0 = torch.zeros(4, 4, dtype=torch.float64)
    z0[[0, 1, 2, 3], [0, 1, 2, 3]] = 1.
    zc = torch.zeros(4, 4, dtype=torch.float64)
    zc[[0, 1, 2, 3], [1, 1, 3, 2]] = 1.
    o = toy(q0, q1, lambda c, qc: zc.clone(), z0, [0, 1, 2, 3], [1, 0, 3, 2], [1, 2, 1, 2], [2, 1, 2, 1])
    ok('protocol: conversion 3/4 events, conv_both 1/2 pairs, n_conv_pairs 2', o['n_conv_pairs'] == 2 and o['nc']['conv'] == 0.75
       and o['nc']['conv_both'] == 0.5, f"conv {o['nc']['conv']} conv_both {o['nc']['conv_both']}")
    # AY P1-4: s -> -s keeps every |s|: the abs label must be 'no change (abs)', not 'directed away (abs)'
    q0, q1 = torch.stack([qa, -qa]), torch.stack([-qa, qa])
    zz = lambda c, qc: torch.zeros(2, 4, dtype=torch.float64)          # noqa: E731
    o = toy(q0, q1, zz, zz('orig', q0), [0, 1], [1, 0], [1, 2], [2, 1])
    ok('protocol (AY P1-4): s -> -s gives abs zero counts E and label_abs no change (abs)',
       o['nc']['n_zero_abs'] == 2 and o['nc']['nG_zero_abs'] == 2 and XE.label_abs(o) == 'no change (abs)', XE.label_abs(o))


def label_unit():
    def mk(fG=0.9, fGr=0.7, fS=0.9, conv=0.5, convr=0.3, ncp=2, nz=0, nGz=0, dmz=0, abs_same=True):
        nc = dict(fS=fS, fG=fG, n_zero=nz, nG_zero=nGz, dm_zero=dmz, conv=conv, agreement=0.)
        rp = dict(fS=0.99, fG=fGr, conv=convr, agreement=0.)
        for d_ in (nc, rp):
            for k in ('fS', 'fG'):
                d_[k + '_abs'] = d_[k] if abs_same else 0.
        nc['n_zero_abs'], nc['nG_zero_abs'] = (nz, nGz) if abs_same else (10, 10)
        return dict(E=10, n_diff=8, n_conv_pairs=ncp, nc=nc, rand=rp)          # 4 hetero-value pairs
    ok('label: boundary (fG 0.90, +0.20, fS 0.90, conv 0.50, +0.20, coverage 2 / 4 pairs) -> detected (fS_rand irrelevant)',
       XE.label(mk()) == 'detected')
    ok('label: all-zero -> no change', XE.label(mk(nz=10, nGz=10, dmz=8)) == 'no change')
    for name, kw in (('fG below 0.90', dict(fG=0.8999)), ('fS below 0.90', dict(fG=0.95, fS=0.8999)),
                     ('fG - fG_rand below 0.20', dict(fG=0.91, fGr=0.7101)), ('conv below 0.50', dict(conv=0.4999)),
                     ('conv - conv_rand below 0.20', dict(conv=0.6, convr=0.4001)), ('coverage 1 / 4 pairs', dict(ncp=1)),
                     ('conv undefined', dict(conv=None, convr=None, ncp=0))):
        ok(f'label: {name} -> not detected', XE.label(mk(**kw)) == 'not detected', XE.label(mk(**kw)))
    ok('label: fG <= 0.10 with >= 90 % nonzero G -> directed away', XE.label(mk(fG=0.1, fS=0., nGz=1)) == 'directed away')
    ok('label: fG <= 0.10 with 2 / 10 zero G -> not detected', XE.label(mk(fG=0.1, fS=0., nGz=2)) == 'not detected')
    ok('label_abs uses its own zero counts (signed all nonzero, abs all zero -> no change (abs))',
       XE.label_abs(mk(nz=0, nGz=0, dmz=8, abs_same=False)) == 'no change (abs)')


@torch.no_grad()
def leak_checks(dev):
    d = XD.make(128, 9, 'test', pairs=True)
    X = torch.from_numpy(d['x'])
    i2 = torch.as_tensor(np.arange(len(X)) ^ 1)
    for cond in 'FML':
        m = build(cond, dev)
        s = m.data_block[0].ssa
        with XE.Hooks(s) as hk:
            z_plain, _ = XE.fwd(m, hk, X, dev=dev)
        mk = XD.Masks(m, kv=False, hip=False, neo=False).install()
        with XE.Hooks(s) as hk:
            z_id, _ = XE.fwd(m, hk, X, dev=dev)
        mk.remove()
        ok(f'{cond}: masks installed but all off = plain forward (bitwise)', torch.equal(z_plain, z_id))
        with XE.Hooks(s) as hk:
            z0, c0 = XE.fwd(m, hk, X, dev=dev)
            zs, _ = XE.fwd(m, hk, X, give=c0['q'][i2].clone(), dev=dev)
        ok(f'{cond}: WITHOUT masks the cue token changes K / V column 0 within pairs (the K / V cue path exists)',
           not torch.equal(c0['k'][:, 0::2, 0], c0['k'][:, 1::2, 0]) and not torch.equal(c0['v'][:, 0::2, 0], c0['v'][:, 1::2, 0]))
        if cond == 'F':                       # (M's memoryless query is too small at this init for the leak to cross the attention LIF)
            ok('F: WITHOUT masks the partner queries do not reproduce the partner logits (leak reaches the logits)', not torch.equal(zs, z0[i2]))
        mk = XD.Masks(m).install()
        with XE.Hooks(s) as hk:
            z1, c1 = XE.fwd(m, hk, X, dev=dev)
            k, v, q = c1['k'], c1['v'], c1['q']
            ok(f'{cond}: test model is active (K / V firing > 0.01, logits vary)', float(k.mean()) > 0.01 and float(v.mean()) > 0.01
               and float(z1.std(0).max()) > 0, f'k {float(k.mean()):.3f} v {float(v.mean()):.3f}')
            ok(f'{cond}: masks: K / V equal within pairs, cue column 0', torch.equal(k[:, 0::2], k[:, 1::2]) and torch.equal(v[:, 0::2], v[:, 1::2])
               and bool((k[:, :, 0] == 0).all()) and bool((v[:, :, 0] == 0).all()))
            zs1, _ = XE.fwd(m, hk, X, give=q[i2].clone(), dev=dev)
            if cond != 'L':
                ok(f'{cond}: masks: partner queries reproduce partner logits bitwise (no cue path besides q)', torch.equal(zs1, z1[i2]))
            q7 = q.clone()
            q7[:, 7] = q[i2, 7]
            z7, _ = XE.fwd(m, hk, X, give=q7, dev=dev)
            if cond != 'L':
                ok(f'{cond}: masks: replacing only the query at t* = 7 reproduces partner logits bitwise', torch.equal(z7, z1[i2]))
            if cond == 'M':
                ok('M: logits equal within pairs (cue-blind by construction)', torch.equal(z1[0::2], z1[1::2]))
            if cond == 'L':
                ok('L: query at t* equal within pairs (cue-blind query)', torch.equal(q[0::2, 7], q[1::2, 7]))
            if cond == 'F':
                ok('F: query at t* differs within pairs (cue reaches the query)', not torch.equal(q[0::2, 7], q[1::2, 7]))
            X2 = X.clone().reshape(len(X), 8, 32)                      # value-blind query (the registered gate value_blind_query)
            X2[:, 1:7, XD.VAL] = X2[:, 1:7, XD.VAL] + 3.0
            _, c2 = XE.fwd(m, hk, X2.reshape(len(X), 1, 256), dev=dev)
            ok(f'{cond}: query value-blind (candidate value parts changed -> every query bitwise equal)', torch.equal(c2['q'], q))
            ok(f'{cond}: candidate value parts do reach K / V (AY P1-1: value can shape K)', not torch.equal(c2['k'], k))
            if cond == 'F':
                X3 = X.clone().reshape(len(X), 8, 32)
                X3[:, 1:7, XD.KEY] = X3[:, 1:7, XD.KEY] + 3.0
                _, c3 = XE.fwd(m, hk, X3.reshape(len(X), 1, 256), dev=dev)
                ok('F: Neocortex sees the keys (key parts changed -> queries change)', not torch.equal(c3['q'][:, 7], q[:, 7]))
        mk.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    gen_checks()
    analytic_checks()
    protocol_unit()
    label_unit()
    leak_checks(dev)
    if a.ckpt:
        for c in a.ckpt.split(','):
            try:
                XD.restore(c, dev)
                refused = False
            except RuntimeError:
                refused = True
            ok('restore refuses a config without the mask record unless legacy_ok (AY P2-2)', refused)
            r = XE.eval_ckpt(c, npairs=64, dev=dev, legacy_ok=True)   # gates only; the readings are computed, not printed
            ok(f"checkpoint gates ({r['cond']}, 64 pairs; replay skipped on a subset)", r['gates_pass'],
               f"failed {r['gates_failed']} gates {r['gates']} report {r['report']}")
    print('ALL PASS' if all(RES) else f'FAILED {RES.count(False)} / {len(RES)}')
    print(f'{RES.count(True)} PASS, {RES.count(False)} FAIL')
    sys.exit(0 if all(RES) else 1)


if __name__ == '__main__':
    main()
