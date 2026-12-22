"""MODI 2026-12-23 (qa28 X+; revised after the Codex plan audit AY): the known-address intervention protocol on the synthetic retrieval
task (xplus_data.py), its analytic positive / negative references, the evaluation of trained F / M / L checkpoints (train_xplus.py) with
fail-closed gates, and the strict judge.

Swap event e: an original test sequence i (cue -> correct candidate slot pos_old, value v_old) and its pair partner i' (the other cue ->
correct slot pos_new = the distractor of i, value v_new); both directions of every pair are events (2 x 2048 = 4096; the 2048 pairs are
the resampling unit, the events are not independent). The keys / values, the query patch and every other token are identical within a
pair (gate). The correct address = the candidate slot the generator designates (no assumption that a trained K is a pure symbol code;
the hippocampus embeds the whole token, so a candidate's value also shapes its K -- AY P1-1).
At the readout position t* = 7, per condition query q_c: s_c[t, h, j] = gamma q_c[h] . K[t, h, j] (T_h steps, heads, keys; no bias).
  conditions  raw = q' (the partner's query at t*); nc = q' rescaled to the per-head norm of q (PRIMARY, as qa19); rand0..2 = q rotated
            by the per-head angle(q, q') in a random direction (generic-perturbation reference; it matches the per-head angle and norm
            only, not the joint change across heads nor the data distribution -- AY P2-5).
  per-event sums over (t, h):  d_new = change of s[new], d_old = change of s[old], d_oth = change of the mean score of the 5
            non-candidate keys (4 fillers + the query patch);  Delta = d_new - d_old (AW2's pairwise D shift);  G = d_new - d_oth
            (the relative score gain of the new correct candidate over the non-candidate keys; NOT a guarantee that s[new] rose --
            AY P1-2);  the same on |s| ('abs', magnitude readings).  Per-head arrays of every fraction are stored (AY P2-9).
  prediction  the condition query replaces q at t* only. Conversion set (AY P1-3) = the pairs with v_a != v_b whose two members are
            both predicted correctly by the original model; on its events, conv = share whose prediction became v_new (v_old -> v_new),
            conv_both = share of its pairs that converted in both directions; agreement (new_label_agreement) = argmax == v_new over all
            events with v_old != v_new (report; the former 'follow'); margin shift dm on those events (report).
  joint (report)  joint3 = share of events with G > 0, Delta > 0 and d_new > 0; joint_conv = share of conversion events with G > 0,
            Delta > 0 and converted.  Tolerance fractions G / Delta > 1e-6 (1 + sum_{t,h} max_j |s_0|) (report, AY P2-5).
  bootstrap (report)  2.5 / 97.5 % of fG_nc - fG_rand and conv_nc - conv_rand over 2000 pair resamples.
Registered labels (prereg section 6; label v3 after AY):
  R1  fG_nc >= 0.90 and fG_nc - fG_rand >= 0.20 and fS_nc >= 0.90
  R2  n_conv_pairs >= 0.50 x the number of hetero-value pairs (coverage; = pair acc >= 0.50, as 'learned') and conv_nc >= 0.50 and
      conv_nc - conv_rand >= 0.20.  (Draft value before the pilot-data check: n_conv_pairs >= 50. Replaced because on the pilot data
      NEG_ROT / NEG_ROTP failed R2 only by that count (49 / 43 pairs) while their conv_nc was 1.000: on the conversion set a query that
      carries the cue converts by construction (linear analytic readout: exactly), so the set coverage, not the rate, separates them.
      R2 is therefore a conditional manipulation check; the address-directed part of 'detected' is R1.)
  'detected' = R1 and R2; 'no change' = every Delta_nc, G_nc and dm_nc exactly 0; 'directed away' = fG_nc <= 0.10 with G_nc != 0 on
  >= 90 % of events; else 'not detected'. The abs label uses its own zero counts (n_zero_abs, nG_zero_abs; AY P1-4); an abs-only pass
  is reported as 'only the magnitude readings met the preregistered criteria' (no negative-weight claim).
  label_v1 = the first draft (Delta only + agreement); it failed the analytic positive control on the pilot data (fS_rand 0.992);
  label_v2 = G + agreement (the state of the first report). Both kept for disclosure only.
Analytic references (float64, no training; one head, one step, gamma = 14^-0.5; K_j / V_j = key / value part of token j for j != 0;
logits_c = <Z, value pattern c> / sqrt(14), Z = sum_j s_j V_j):  POS q = the cue token's key part;  NEG_ROT q = R x cue key part, R ONE
fixed random orthogonal 14 x 14;  NEG_ROTP q = R_p x cue key part, R_p an independent random orthogonal matrix per pair (the same for
its two members; AY P2-4);  NEG_ANTI q = - cue key part;  NEG_BLIND q = the mean key pattern. Valid protocol = POS detected with acc >=
0.95 and pair acc >= 0.90, NEG_ROT and NEG_ROTP not detected, NEG_ANTI directed away, NEG_BLIND no change. They check the implementation
and a limited sensitivity; they do not estimate a general false-detection rate.
usage (classification folder): python -B xplus_eval.py --analytic [--data_seed 1] | --ckpt <run dir> | --summarize <analytic.json>
  <raw.txt> <row.json ...> | --require_registered.  Exit 2 = a failed gate (the row is still written), 3 = a STOP verdict.
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xplus_data as XD  # noqa: E402

VERSION = 'qa28-eval-v3'
REG_TAG = 'exp/nsmt-flif-neo-20261223-qa28-prereg'   # the snapshot tag of the registration (set by the coordinator; checked by the judge)
CODE_FILES = ('xplus_data.py', 'xplus_eval.py', 'train_xplus.py', 'scripts/run_xplus.sh', 'scripts/qa28_xplus_driver.sh',
              'model.py', 'layers.py', 'neurons.py', 'config.py', 'load_model.py', 'utils.py')
TOL_NORM, TOL_ANG, TOL_REL = 1e-5, 1e-4, 1e-6
NRAND = 3
NBOOT = 2000
DATA_SEED_REG, NPAIRS_REG, EPOCHS_REG, EMB_REG, HEADS_REG = 1, 2048, 30, 128, 8
SEEDS_REG = (42, 7, 2026, 123, 1024)
TH = dict(fG=0.90, dfG=0.20, fS=0.90, conv=0.50, dconv=0.20, conv_cover=0.50, away=0.10, away_nz=0.90)
POS_GATE = dict(acc=0.95, pair_acc=0.90)
REFS_WANT = {'POS': 'detected', 'NEG_ROT': 'not detected', 'NEG_ROTP': 'not detected', 'NEG_ANTI': 'directed away',
             'NEG_BLIND': 'no change'}
LEARN = dict(pair_acc=0.50, acc=XD.CUE_BLIND_ACC + 0.10)
REQ_GATES = ('kv_pair_equal', 'kv_cue_zero', 'kv_binary', 'shapes_ok', 'finite_ok', 'own_query_bitwise', 'z_recon_ok', 'state_same',
             'nc_rand_err_ok', 'replay_acc', 'value_blind_query', 'interv_kv_equal', 'interv_z_recon_ok')
REQ_GATES_FM = ('given_query_noleak', 'raw_t_equals_partner')
REQ_GATES_ML = ('q_t_pair_equal', 'm_l_query_cue_blind')
FRAC_KEYS = ('fS', 'fG', 'fS_abs', 'fG_abs', 'fS_tol', 'fG_tol', 'joint3', 'agreement', 'fM', 'conv', 'conv_both', 'joint_conv', 'acc')
POOL_KEYS = FRAC_KEYS


def stop(msg):
    raise RuntimeError(f'STOP: {msg}')


# ------------------------------------------------------------------------------------------------------------ geometry
def angle_rad(a, b):
    an, bn = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2((an - bn).norm(dim=-1), (an + bn).norm(dim=-1))
    return torch.where((a == b).all(-1), torch.zeros_like(ang), ang)


def norm_control(q, q2):
    n1, n2 = q.norm(dim=-1, keepdim=True), q2.norm(dim=-1, keepdim=True)
    if bool((n1 <= 1e-12).any()) or bool((n2 <= 1e-12).any()):
        stop('zero-norm query head under norm control')
    return torch.where((q2 == q).all(-1, keepdim=True), q, q2 * (n1 / n2))


def rotate(q, q2, gen):
    n1 = q.norm(dim=-1, keepdim=True)
    qh = q / n1
    th = angle_rad(q, q2)[..., None]
    u = torch.randn(q.shape, generator=gen, dtype=torch.float64)
    u = u - (u * qh).sum(-1, keepdim=True) * qh
    u = u / u.norm(dim=-1, keepdim=True)
    return torch.where((q2 == q).all(-1, keepdim=True), q, n1 * (torch.cos(th) * qh + torch.sin(th) * u))


def gen_for(tag, draw):
    h = hashlib.sha256(f'xplus|{tag}|{draw}'.encode()).hexdigest()
    return torch.Generator().manual_seed(int(h[:15], 16))


def events(d):
    """(i, i') index arrays of the swap events: both directions of every pair (pairs are interleaved [m0, m1])."""
    M = len(d['y'])
    if M % 2 or not (d['pair'][0::2] == d['pair'][1::2]).all() or not (d['pair'][0::2] == np.arange(M // 2)).all():
        stop('test data are not interleaved pairs')
    i = np.arange(M)
    return i, i ^ 1


# ------------------------------------------------------------------------------------------------------------ protocol
def _frac(x):
    return float(x.double().mean()) if x.numel() else None


def protocol(q0, q1, K, gamma, pos_old, pos_new, v_old, v_new, readout, z0, f32=True, tag='m'):
    """q0, q1 [E, H, dh] float64 (original / partner query at t*); K [T, E, H, N, dh] float64 keys of the original sequences (= the
    partners', gate); readout(name, qc [E, H, dh]) -> logits [E, n_cls] float64; z0 [E, n_cls] original logits. Events are the
    interleaved pair members (event e belongs to pair e // 2). Returns the readings (no label)."""
    E, H = q0.shape[0], q0.shape[1]
    if E % 2:
        stop('odd number of events')
    rnd = (lambda x: x.float().double()) if f32 else (lambda x: x)
    conds = {'raw': rnd(q1), 'nc': rnd(norm_control(q0, q1))}
    for r in range(NRAND):
        conds[f'rand{r}'] = rnd(rotate(q0, q1, gen_for(tag, r)))
    n0 = q0.norm(dim=-1)
    ch = ~(q1 == q0).all(-1)
    err = dict(nc_norm=0., nc_dir_deg=0., rand_norm=0., rand_ang=0.)
    if bool(ch.any()):
        err['nc_norm'] = float(((conds['nc'].norm(dim=-1) - n0).abs() / n0)[ch].max())
        err['nc_dir_deg'] = float(torch.rad2deg(angle_rad(conds['nc'], q1))[ch].max())
        th = angle_rad(q0, q1)
        for r in range(NRAND):
            qc = conds[f'rand{r}']
            err['rand_norm'] = max(err['rand_norm'], float(((qc.norm(dim=-1) - n0).abs() / n0)[ch].max()))
            err['rand_ang'] = max(err['rand_ang'], float(torch.rad2deg((angle_rad(q0, qc) - th).abs())[ch].max()))
    ar = torch.arange(E)
    po, pn = torch.as_tensor(pos_old), torch.as_tensor(pos_new)
    vo, vn = torch.as_tensor(v_old), torch.as_tensor(v_new)
    N = K.shape[-2]
    oth = torch.ones(E, N, dtype=torch.float64)
    oth[:, XD.CUE_POS] = 0.
    oth[ar, po] = 0.
    oth[ar, pn] = 0.
    if not bool((oth.sum(1) == N - 3).all()) or bool((po == pn).any()):
        stop('candidate / non-candidate key mask')
    diff = vo != vn
    pred0 = z0.argmax(1)
    okp = (pred0 == vo).reshape(-1, 2).all(1)                              # [P] both members originally correct
    cset_p = okp & diff.reshape(-1, 2)[:, 0]
    cset = cset_p.repeat_interleave(2)                                     # [E]

    def sc(q):
        return (gamma * torch.einsum('ehd,tehnd->tehn', q, K)).permute(1, 0, 2, 3)   # [E, T, H, N]

    def parts(s, absol):
        a = s.abs() if absol else s
        return a[ar, :, :, pn], a[ar, :, :, po], (a * oth[:, None, None, :]).sum(-1) / (N - 3)   # each [E, T, H]
    s0 = sc(q0)
    P0 = {b: parts(s0, b) for b in (False, True)}
    D0 = (P0[False][0] - P0[False][1]).sum((1, 2))
    tol = TOL_REL * (1 + s0.abs().amax(-1).sum((1, 2)))
    out = {'E': int(E), 'H': int(H), 'n_diff': int(diff.sum()), 'n_conv_pairs': int(cset_p.sum()), 'err': err,
           'mean_absD0': float(D0.abs().mean()), 'acc0': float((pred0 == vo).double().mean())}
    m0 = z0[ar, vn] - z0[ar, vo]
    per_pair = {}
    for c, qc in conds.items():
        s = sc(qc)
        rec = {}
        for b, sfx in ((False, ''), (True, '_abs')):
            nw, ol, ot = parts(s, b)
            nw0, ol0, ot0 = P0[b]
            dn, do, dt = nw - nw0, ol - ol0, ot - ot0                       # [E, T, H]
            dl, dg = (dn - do).sum((1, 2)), (dn - dt).sum((1, 2))
            rec['fS' + sfx], rec['fG' + sfx] = _frac(dl > 0), _frac(dg > 0)
            rec['n_zero' + sfx], rec['nG_zero' + sfx] = int((dl == 0).sum()), int((dg == 0).sum())
            rec['fS_head' + sfx] = ((dn - do).sum(1) > 0).double().mean(0).tolist()
            rec['fG_head' + sfx] = ((dn - dt).sum(1) > 0).double().mean(0).tolist()
            if not b:
                dsn = dn.sum((1, 2))
                rec.update(mean_d_new=float(dsn.mean()), mean_d_old=float(do.sum((1, 2)).mean()), mean_d_oth=float(dt.sum((1, 2)).mean()),
                           f_new_up=_frac(dsn > 0), n_new_zero=int((dsn == 0).sum()), mean_delta=float(dl.mean()), mean_G=float(dg.mean()),
                           fS_tol=_frac(dl > tol), fG_tol=_frac(dg > tol), joint3=_frac((dg > 0) & (dl > 0) & (dsn > 0)),
                           r=(float(dl.mean()) / out['mean_absD0']) if out['mean_absD0'] > 0 else None)
                gpos, dpos = dg > 0, dl > 0
        z = readout(c, qc)
        pred = z.argmax(1)
        dm = (z[ar, vn] - z[ar, vo] - m0)[diff]
        conv_e = (pred == vn)
        rec.update(agreement=_frac(conv_e[diff]), fM=_frac(dm > 0), dm_zero=int((dm == 0).sum()),
                   mean_dm=float(dm.mean()) if dm.numel() else None, acc=_frac(pred == vo),
                   conv=_frac(conv_e[cset]), conv_both=_frac(conv_e.reshape(-1, 2).all(1)[cset_p]),
                   joint_conv=_frac((gpos & dpos & conv_e)[cset]))
        out[c] = rec
        per_pair[c] = dict(g=gpos.double().reshape(-1, 2).mean(1), cv=conv_e.double().reshape(-1, 2).mean(1))
    out['rand'] = {k: (None if any(out[f'rand{r}'][k] is None for r in range(NRAND)) else
                       float(np.mean([out[f'rand{r}'][k] for r in range(NRAND)]))) for k in POOL_KEYS}
    # pair bootstrap (report): the 2048 pairs are the resampling unit
    g = torch.Generator().manual_seed(int(hashlib.sha256(f'xplus-boot|{tag}'.encode()).hexdigest()[:15], 16))
    P = E // 2
    gr = sum(per_pair[f'rand{r}']['g'] for r in range(NRAND)) / NRAND
    cr = sum(per_pair[f'rand{r}']['cv'] for r in range(NRAND)) / NRAND
    idx = torch.randint(0, P, (NBOOT, P), generator=g)
    bG = (per_pair['nc']['g'] - gr)[idx].mean(1)
    boot = dict(dfG=[float(bG.quantile(0.025)), float(bG.quantile(0.975))])
    cp = torch.nonzero(cset_p).flatten()
    if len(cp):
        idc = cp[torch.randint(0, len(cp), (NBOOT, len(cp)), generator=g)]
        bC = (per_pair['nc']['cv'] - cr)[idc].mean(1)
        boot['dconv'] = [float(bC.quantile(0.025)), float(bC.quantile(0.975))]
    else:
        boot['dconv'] = None
    out['boot'] = boot
    return out


def r2_of(o):
    """R2 (conversion; AY P1-3 decision, coverage rule after the pilot-data check)"""
    nc, rp = o['nc'], o['rand']
    return bool(o['n_conv_pairs'] > 0 and o['n_conv_pairs'] >= TH['conv_cover'] * (o['n_diff'] // 2) and nc['conv'] is not None
                and rp['conv'] is not None and nc['conv'] >= TH['conv'] and nc['conv'] - rp['conv'] >= TH['dconv'])


def label(o, absol=False):
    """registered label v3 (AY): R1 on G (and Delta), R2 on the conversion rate; abs = the same with the abs zero counts."""
    sfx = '_abs' if absol else ''
    nc, rp, E = o['nc'], o['rand'], o['E']
    if nc['n_zero' + sfx] == E and nc['nG_zero' + sfx] == E and nc['dm_zero'] == o['n_diff']:
        return 'no change'
    r1 = nc['fG' + sfx] >= TH['fG'] and nc['fG' + sfx] - rp['fG' + sfx] >= TH['dfG'] and nc['fS' + sfx] >= TH['fS']
    r2 = r2_of(o)
    if r1 and r2:
        return 'detected'
    if nc['fG' + sfx] <= TH['away'] and (E - nc['nG_zero' + sfx]) >= TH['away_nz'] * E:
        return 'directed away'
    return 'not detected'


def label_abs(o):
    return label(o, True) + ' (abs)'


def label_old(o, ver):
    """v1 (Delta + agreement) and v2 (G + agreement): the superseded drafts, disclosure only"""
    nc, rp, E = o['nc'], o['rand'], o['E']
    k = 'fS' if ver == 1 else 'fG'
    if nc['n_zero'] == E and (ver == 1 or nc['nG_zero'] == E) and nc['dm_zero'] == o['n_diff']:
        return 'no change'
    r1 = nc[k] >= 0.90 and nc[k] - rp[k] >= 0.20 and (ver == 1 or nc['fS'] >= 0.90)
    r2 = nc['agreement'] is not None and nc['agreement'] >= 0.50 and nc['agreement'] - rp['agreement'] >= 0.20
    if r1 and r2:
        return 'detected'
    if nc[k] <= 0.10 and (E - nc['n_zero' if ver == 1 else 'nG_zero']) >= 0.90 * E:
        return 'directed away'
    return 'not detected'


def all_labels(o):
    return dict(label=label(o), label_abs=label_abs(o), label_v1=label_old(o, 1), label_v2=label_old(o, 2))


# ------------------------------------------------------------------------------------------------------------ analytic
def analytic_refs(P):
    g = np.random.default_rng(XD.TASK_SEED + 7)
    R, _ = np.linalg.qr(g.standard_normal((XD.DK, XD.DK)))
    K, _ = XD.vocab()
    gp = torch.Generator().manual_seed(XD.TASK_SEED + 11)
    Rp, _ = torch.linalg.qr(torch.randn(P, XD.DK, XD.DK, generator=gp, dtype=torch.float64))
    return torch.as_tensor(R), torch.as_tensor(K.mean(0)), Rp


def analytic(data_seed, npairs=NPAIRS_REG):
    d = XD.make(npairs, data_seed, 'test', pairs=True)
    tok = torch.as_tensor(d['tok']).double()
    i, i2 = events(d)
    Kp = tok[:, :, XD.KEY].clone()
    Vp = tok[:, :, XD.VAL].clone()
    Kp[:, XD.CUE_POS] = 0.
    Vp[:, XD.CUE_POS] = 0.
    if not (torch.equal(Kp[i], Kp[i2]) and torch.equal(Vp[i], Vp[i2])):
        stop('analytic: K / V differ within a pair')
    _, Vvoc = XD.vocab()
    Vvoc = torch.as_tensor(Vvoc)
    gamma = XD.DK ** -0.5
    R, kmean, Rp = analytic_refs(npairs)
    cue = tok[:, XD.CUE_POS, XD.KEY]
    Rpe = Rp.repeat_interleave(2, 0)                                       # [E, 14, 14]: the pair's matrix for both members
    qs = {'POS': cue, 'NEG_ROT': cue @ R.T, 'NEG_ROTP': torch.einsum('eij,ej->ei', Rpe, cue), 'NEG_ANTI': -cue,
          'NEG_BLIND': kmean.expand_as(cue).clone()}
    Ke = Kp[i].unsqueeze(0).unsqueeze(2)                                  # [1, E, 1, N, dk]
    Ve = Vp[i]

    def ro(name, qc):
        s = gamma * torch.einsum('ehd,tehnd->tehn', qc, Ke)[0, :, 0]       # [E, N]
        return torch.einsum('en,end->ed', s, Ve) @ Vvoc.T / math.sqrt(XD.DV)
    rows = {}
    diffp = d['v_a'][0::2] != d['v_b'][0::2]
    for name, q in qs.items():
        q0, q1 = q[i].unsqueeze(1), q[i2].unsqueeze(1)
        z0 = ro('orig', q0)
        o = protocol(q0, q1, Ke, gamma, d['pos_ok'][i], d['pos_ok'][i2], d['y'][i], d['y'][i2], ro, z0, f32=False, tag=f'an{name}')
        o['pair_acc'] = float(((z0.argmax(1).numpy() == d['y'][i]).reshape(-1, 2).all(1))[diffp].mean())
        o.update(all_labels(o))
        rows[name] = o
    return dict(version=VERSION, data_seed=int(data_seed), npairs=int(npairs), data_x_sha=hashlib.sha256(d['x'].tobytes()).hexdigest()[:16],
                refs=rows, protocol_valid=protocol_valid(rows), want=REFS_WANT, pos_gate=POS_GATE)


def protocol_valid(refs):
    if set(refs) != set(REFS_WANT):
        return False
    if any(refs[k]['label'] != v for k, v in REFS_WANT.items()):
        return False
    return refs['POS']['acc0'] >= POS_GATE['acc'] and refs['POS']['pair_acc'] >= POS_GATE['pair_acc']


# ------------------------------------------------------------------------------------------------------------ trained
class Hooks:
    def __init__(self, ssa):
        self.ssa, self.mode, self.give_b, self.cap, self.nq = ssa, 'cap', None, {}, 0

    def __enter__(self):
        s = self.ssa
        self.h = [s.q_bn.register_forward_hook(self._q), s.k_lif.register_forward_hook(lambda m, i, o: self._put('k', o)),
                  s.v_lif.register_forward_hook(lambda m, i, o: self._put('v', o)),
                  s.attn_lif.register_forward_pre_hook(lambda m, i: self._put('z', i[0]))]
        return self

    def _put(self, n, t):
        self.cap.setdefault(n, []).append(t.detach().clone())

    def _q(self, mod, inp, out):
        self.nq += 1
        if self.mode == 'give':
            g = self.give_b
            if g is None or g.shape != (out.shape[0], out.shape[2], out.shape[1]) or g.dtype != out.dtype:
                stop('given query shape')
            return g.transpose(-1, -2).contiguous()
        self._put('q', out.transpose(-1, -2))
        return None

    def __exit__(self, *e):
        for h in self.h:
            h.remove()
        return False


@torch.no_grad()
def fwd(m, hk, X, give=None, bs=1024, dev='cuda'):
    from spikingjelly.clock_driven import functional
    hk.cap, zs = {}, []
    hk.mode = 'give' if give is not None else 'cap'
    for s in range(0, len(X), bs):
        hk.give_b = give[s:s + bs].to(dev) if give is not None else None
        n0 = hk.nq
        functional.reset_net(m)
        z = m(X[s:s + bs].to(dev))
        functional.reset_net(m)
        if hk.nq - n0 != 1:
            stop(f'{hk.nq - n0} q_bn calls in one forward')
        zs.append((z[0] if isinstance(z, tuple) else z).detach().double().cpu())
    hk.mode, hk.give_b = 'cap', None
    cap = {k: (torch.cat(v, 0) if k == 'q' else torch.cat(v, 1)).cpu() for k, v in hk.cap.items()}
    return torch.cat(zs, 0), cap


def state_hash(m):
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(os.path.realpath(p), 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def git(*a):
    r = subprocess.run(['git', '-C', HERE, *a], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def code_dirty():
    r = subprocess.run(['git', '-C', HERE, 'status', '--porcelain', '--untracked-files=all', '--', *CODE_FILES],
                       capture_output=True, text=True)
    return r.returncode != 0 or bool(r.stdout.strip())


def cond_of(ns):
    return 'L' if int(getattr(ns, 'neo_late_fuse', 0) or 0) else ('M' if ns.neo_memoryless else 'F')


def eval_ckpt(run_dir, npairs=None, dev='cuda', legacy_ok=False):
    m, ns = XD.restore(run_dir, dev, legacy_ok=legacy_ok)
    cond = cond_of(ns)
    s = m.data_block[0].ssa
    H = s.num_heads
    full = npairs in (None, int(ns.xp_npairs))
    d = XD.make(int(npairs or ns.xp_npairs), int(ns.xp_data_seed), 'test', pairs=True)
    X = torch.from_numpy(d['x'])
    sh0 = state_hash(m)
    i, i2 = events(d)
    I2 = torch.as_tensor(i2)
    t = XD.QUERY_POS
    gates, report = {}, {}
    with Hooks(s) as hk:
        z, cap = fwd(m, hk, X, dev=dev)
        q, k, v, zz = cap['q'], cap['k'], cap['v'], cap['z']                # q [M, N, C]; k / v / z [T, M, N, C]
        M_, C = q.shape[0], q.shape[-1]
        dh = C // H
        gates['shapes_ok'] = bool(q.shape == (M_, XD.N_TOK, C) and k.shape == v.shape == zz.shape == (k.shape[0], M_, XD.N_TOK, C)
                                  and z.shape == (M_, XD.N_VALS) and C == H * dh)
        gates['kv_binary'] = bool(((k == 0) | (k == 1)).all() and ((v == 0) | (v == 1)).all())
        gates['finite_ok'] = bool(torch.isfinite(q).all() and torch.isfinite(zz).all() and torch.isfinite(z).all())
        gates['kv_pair_equal'] = bool(torch.equal(k[:, 0::2], k[:, 1::2]) and torch.equal(v[:, 0::2], v[:, 1::2]))
        gates['kv_cue_zero'] = bool((k[:, :, XD.CUE_POS] == 0).all() and (v[:, :, XD.CUE_POS] == 0).all())
        z_own, _ = fwd(m, hk, X, give=q.clone(), dev=dev)
        gates['own_query_bitwise'] = bool(torch.equal(z_own, z))
        z_sw, _ = fwd(m, hk, X, give=q[I2].clone(), dev=dev)                # every position: the partner's queries
        q7 = q.clone()
        q7[:, t] = q[I2, t]
        z7, _ = fwd(m, hk, X, give=q7, dev=dev)
        if cond != 'L':
            gates['given_query_noleak'] = bool(torch.equal(z_sw, z[I2]))
            gates['raw_t_equals_partner'] = bool(torch.equal(z7, z[I2]))
        else:
            report['l_late_path_changes'] = bool(not torch.equal(z[0::2], z[1::2]))   # AY P2-6: report, not a gate
        q_eq = bool(torch.equal(q[0::2, t], q[1::2, t]))
        if cond in ('M', 'L'):
            gates['q_t_pair_equal'] = q_eq
        else:
            report['q_t_pair_equal'] = q_eq
        Xv = X.clone().reshape(M_, XD.N_TOK, XD.P)                          # AY P2-2: candidate value change -> no query change
        Xv[:, 1:7, XD.VAL] = Xv[:, 1:7, XD.VAL] + 1.0
        _, cv = fwd(m, hk, Xv.reshape(M_, 1, -1), dev=dev)
        gates['value_blind_query'] = bool(torch.equal(cv['q'], q))
        Kh = k.double().reshape(k.shape[0], M_, XD.N_TOK, H, dh).permute(0, 1, 3, 2, 4)   # [T, M, H, N, dh]
        Vh = v.double().reshape(v.shape[0], M_, XD.N_TOK, H, dh).permute(0, 1, 3, 2, 4)
        qh = q.double().reshape(M_, XD.N_TOK, H, dh)

        def zrec(qt):
            sc = s.scale * torch.einsum('mhd,tmhnd->tmhn', qt, Kh)
            return torch.einsum('tmhn,tmhnd->tmhd', sc, Vh).reshape(k.shape[0], M_, C)
        zt = zz[:, :, t].double()
        gates['z_recon_maxabs'] = float((zrec(qh[:, t]) - zt).abs().max())
        gates['z_recon_ok'] = gates['z_recon_maxabs'] <= 1e-4 * (1 + float(zt.abs().max()))
        ig = dict(kv=True, zr=True, zmax=0., fin=True)

        def ro(name, qc):
            g = q.clone()
            g[:, t] = qc.reshape(len(qc), C).float()
            zc, cc = fwd(m, hk, X, give=g, dev=dev)
            ig['kv'] = ig['kv'] and torch.equal(cc['k'], k) and torch.equal(cc['v'], v)
            ztc = cc['z'][:, :, t].double()
            e = float((zrec(g[:, t].double().reshape(M_, H, dh)) - ztc).abs().max())
            ig['zmax'] = max(ig['zmax'], e)
            ig['zr'] = ig['zr'] and e <= 1e-4 * (1 + float(ztc.abs().max()))
            ig['fin'] = ig['fin'] and bool(torch.isfinite(zc).all())
            return zc
        o = protocol(qh[:, t], qh[I2, t], Kh, s.scale, d['pos_ok'], d['pos_ok'][i2], d['y'], d['y'][i2], ro, z, tag=f'{cond}{ns.seed}')
    gates['interv_kv_equal'] = bool(ig['kv'])
    gates['interv_z_recon_ok'] = bool(ig['zr'] and ig['fin'])
    report['interv_z_recon_maxabs'] = ig['zmax']
    gates['state_same'] = state_hash(m) == sh0
    gates['nc_rand_err_ok'] = (o['err']['nc_norm'] <= TOL_NORM and o['err']['rand_norm'] <= TOL_NORM and o['err']['rand_ang'] <= TOL_ANG
                               and o['err']['nc_dir_deg'] <= TOL_ANG)
    pred = z.argmax(1).numpy()
    ok = pred == d['y']
    diff = d['v_a'][0::2] != d['v_b'][0::2]
    acc, pacc = float(ok.mean()), float((ok[0::2] & ok[1::2])[diff].mean())
    import pandas as pd
    fr = pd.read_csv(os.path.join(run_dir, 'log', 'final+result.csv'), float_precision='round_trip')   # exact (the default parser is not)
    gates['replay_acc'] = bool(float(fr['acc'][0]) == acc and float(fr['pair_acc'][0]) == pacc) if full else None
    if cond in ('M', 'L'):
        gates['m_l_query_cue_blind'] = q_eq and o['nc']['n_zero'] == o['E'] and o['nc']['nG_zero'] == o['E']
    if cond == 'M':
        gates['m_logits_pair_equal'] = bool(torch.equal(z[0::2], z[1::2])) and pacc == 0.
    ms = os.path.join(run_dir, 'model_state')
    row = dict(version=VERSION, run_dir=os.path.realpath(run_dir), cond=cond, seed=int(ns.seed), data_seed=int(ns.xp_data_seed),
               data_sha=getattr(ns, 'xp_data_sha', None), npairs=int(len(d['y']) // 2), emb=int(ns.embed_dim), heads=int(H),
               epochs=int(ns.epoch), mask=[getattr(ns, 'xp_mask_version', None), getattr(ns, 'xp_mask_kv', None),
                                           getattr(ns, 'xp_mask_hip', None), getattr(ns, 'xp_mask_neo', None)],
               train_sha=getattr(ns, 'xp_train_sha', None), train_dirty=getattr(ns, 'xp_train_dirty', None),
               eval_sha=git('rev-parse', '--short=9', 'HEAD'), eval_dirty=code_dirty(),
               model_sha256=file_sha(os.path.join(ms, 'best+model.pt')), config_sha256=file_sha(os.path.join(ms, 'config.pt')),
               acc=acc, pair_acc=pacc, fr_acc=float(fr['acc'][0]), fr_pair_acc=float(fr['pair_acc'][0]),
               cue_blind_ceiling=XD.sample_ceiling(d), gates=gates, report=report, proto=o, learned=learned(acc, pacc), **all_labels(o))
    bad = [kk for kk in (REQ_GATES + (REQ_GATES_FM if cond != 'L' else ()) + (REQ_GATES_ML if cond != 'F' else ())
                         + (('m_logits_pair_equal',) if cond == 'M' else ())) if gates.get(kk) is not True]
    if not full:
        bad = [kk for kk in bad if kk != 'replay_acc']
    row['gates_failed'] = bad
    row['gates_pass'] = not bad
    return row


def learned(acc, pacc):
    return bool(pacc >= LEARN['pair_acc'] and acc >= LEARN['acc'])


# ------------------------------------------------------------------------------------------------------------ strict judge
def loads_strict(text):
    def hook(pairs):
        ks = [k for k, _ in pairs]
        if len(ks) != len(set(ks)):
            stop(f'duplicate JSON keys {sorted(ks)}')
        return dict(pairs)

    def bad_const(c):
        stop(f'non-finite JSON constant {c}')
    return json.loads(text, object_pairs_hook=hook, parse_constant=bad_const)


def walk_finite(x, where):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, (int, float)):
        if not math.isfinite(x):
            stop(f'{where}: non-finite {x}')
        return
    if isinstance(x, dict):
        for k, v in x.items():
            walk_finite(v, f'{where}.{k}')
        return
    if isinstance(x, list):
        for j, v in enumerate(x):
            walk_finite(v, f'{where}[{j}]')
        return
    stop(f'{where}: unexpected type {type(x)}')


def check_proto(o, where, E_want=None, n_diff_want=None):
    for k in ('E', 'H', 'n_diff', 'n_conv_pairs', 'err', 'mean_absD0', 'acc0', 'nc', 'raw', 'rand', 'boot') + tuple(f'rand{r}' for r in range(NRAND)):
        if k not in o:
            stop(f'{where}: proto.{k} missing')
    E = o['E']
    if (E_want is not None and E != E_want) or E <= 0 or E % 2:
        stop(f'{where}: E {E}')
    if not (0 < o['n_diff'] <= E) or (n_diff_want is not None and o['n_diff'] != n_diff_want) or not (0 <= o['n_conv_pairs'] <= o['n_diff'] // 2):
        stop(f'{where}: n_diff {o["n_diff"]} / n_conv_pairs {o["n_conv_pairs"]}')
    for c in ('raw', 'nc') + tuple(f'rand{r}' for r in range(NRAND)):
        rc = o[c]
        for k in FRAC_KEYS:
            v = rc.get(k, 'missing')
            if v == 'missing' or (v is not None and not (0. <= v <= 1.)):
                stop(f'{where}: {c}.{k} = {v}')
        for k in ('n_zero', 'nG_zero', 'n_zero_abs', 'nG_zero_abs', 'n_new_zero'):
            if not (isinstance(rc.get(k), int) and 0 <= rc[k] <= E):
                stop(f'{where}: {c}.{k}')
        if not (isinstance(rc.get('dm_zero'), int) and 0 <= rc['dm_zero'] <= o['n_diff']):
            stop(f'{where}: {c}.dm_zero')
        for k in ('fS_head', 'fG_head', 'fS_head_abs', 'fG_head_abs'):
            if not (isinstance(rc.get(k), list) and len(rc[k]) == o['H'] and all(0. <= x <= 1. for x in rc[k])):
                stop(f'{where}: {c}.{k}')
    for k in POOL_KEYS:                                                   # the pooled rand values are recomputed
        vals = [o[f'rand{r}'][k] for r in range(NRAND)]
        want = None if any(x is None for x in vals) else float(np.mean(vals))
        if (want is None) != (o['rand'].get(k) is None) or (want is not None and abs(want - o['rand'][k]) > 1e-12):
            stop(f'{where}: rand.{k} does not recompute')
    if o['n_conv_pairs'] == 0 and o['nc']['conv'] is not None:
        stop(f'{where}: conv defined on an empty set')


def check_analytic(an):
    walk_finite(an, 'analytic')
    if an.get('version') != VERSION or an.get('data_seed') != DATA_SEED_REG or an.get('npairs') != NPAIRS_REG:
        stop(f'analytic: version / data seed / npairs {an.get("version")} {an.get("data_seed")} {an.get("npairs")}')
    if set(an.get('refs', {})) != set(REFS_WANT):
        stop(f'analytic: refs {sorted(an.get("refs", {}))}')
    nd = None
    for k, o in an['refs'].items():
        check_proto(o, f'analytic {k}', E_want=2 * NPAIRS_REG, n_diff_want=nd)
        nd = o['n_diff']
        for lk, lv in all_labels(o).items():
            if o.get(lk) != lv:
                stop(f'analytic {k}: stored {lk} {o.get(lk)} != recomputed {lv}')
    if bool(an.get('protocol_valid')) != protocol_valid(an['refs']):
        stop('analytic: stored protocol_valid does not recompute')
    return nd


def parse_raw(path):
    """RESULT lines of raw.txt -> {(cond, seed): fields}; any SKIP / duplicate / malformed line stops."""
    out = {}
    for ln in open(path).read().splitlines():
        if not ln.strip():
            continue
        if not ln.startswith('RESULT '):
            stop(f'raw.txt: non-RESULT line {ln[:80]}')
        f = {}
        for m_ in re.finditer(r"(\w+)=('([^']*)'|\S+)", ln[7:]):
            if m_.group(1) in f:
                stop(f'raw.txt: duplicate field {m_.group(1)}')
            f[m_.group(1)] = m_.group(3) if m_.group(3) is not None else m_.group(2)
        try:
            key = (f.get('cond'), int(f.get('seed', '-1')))
        except ValueError:
            stop(f'raw.txt: bad seed in {ln[:80]}')
        if key in out:
            stop(f'raw.txt: duplicate RESULT {key}')
        out[key] = f
    return out


def check_row(r, raw, reg, nd, verify_files=True):
    where = f"row {r.get('cond')} {r.get('seed')}"
    walk_finite(r, where)
    need = ('version', 'run_dir', 'cond', 'seed', 'data_seed', 'data_sha', 'npairs', 'emb', 'heads', 'epochs', 'mask', 'train_sha',
            'train_dirty', 'eval_sha', 'eval_dirty', 'model_sha256', 'config_sha256', 'acc', 'pair_acc', 'fr_acc', 'fr_pair_acc', 'gates',
            'report', 'proto', 'learned', 'label', 'label_abs', 'label_v1', 'label_v2', 'gates_failed', 'gates_pass', 'cue_blind_ceiling')
    miss = [k for k in need if k not in r]
    if miss:
        stop(f'{where}: missing {miss}')
    if (r['version'] != VERSION or r['data_seed'] != DATA_SEED_REG or r['npairs'] != NPAIRS_REG or r['emb'] != EMB_REG
            or r['heads'] != HEADS_REG or r['epochs'] != EPOCHS_REG or r['mask'] != [XD.MASK_VERSION, 1, 1, 1]):
        stop(f'{where}: setting {r["version"], r["data_seed"], r["npairs"], r["emb"], r["heads"], r["epochs"], r["mask"]}')
    if r['cond'] not in ('F', 'M', 'L') or r['seed'] not in SEEDS_REG:
        stop(f'{where}: cond / seed')
    if not (isinstance(r['data_sha'], str) and re.fullmatch(r'[0-9a-f]{16}', r['data_sha'])):
        stop(f'{where}: data_sha {r["data_sha"]}')
    for k in ('model_sha256', 'config_sha256'):
        if not (isinstance(r[k], str) and re.fullmatch(r'[0-9a-f]{64}', r[k])):
            stop(f'{where}: {k}')
    for k in ('train_sha', 'eval_sha'):
        if not (isinstance(r[k], str) and re.fullmatch(r'[0-9a-f]{9}', r[k])) or (reg is not None and r[k] != reg):
            stop(f'{where}: {k} {r[k]} (registered {reg})')
    if r['train_dirty'] is not False or r['eval_dirty'] is not False:
        stop(f'{where}: dirty code at training / evaluation')
    req = REQ_GATES + (REQ_GATES_FM if r['cond'] != 'L' else ()) + (REQ_GATES_ML if r['cond'] != 'F' else ()) + \
        (('m_logits_pair_equal',) if r['cond'] == 'M' else ())
    badg = [k for k in req if r['gates'].get(k) is not True]
    if badg or r['gates_failed'] or r['gates_pass'] is not True:
        stop(f'{where}: gates {badg} {r["gates_failed"]}')
    check_proto(r['proto'], where, E_want=2 * NPAIRS_REG, n_diff_want=nd)
    for k in ('acc', 'pair_acc', 'fr_acc', 'fr_pair_acc', 'cue_blind_ceiling'):
        if not (0. <= r[k] <= 1.):
            stop(f'{where}: {k}')
    if r['acc'] != r['fr_acc'] or r['pair_acc'] != r['fr_pair_acc'] or r['proto']['acc0'] != r['acc']:
        stop(f'{where}: acc / pair acc disagree with final+result.csv or the protocol')
    if bool(r['learned']) != learned(r['acc'], r['pair_acc']):
        stop(f'{where}: stored learned does not recompute')
    for lk, lv in all_labels(r['proto']).items():
        if r[lk] != lv:
            stop(f'{where}: stored {lk} {r[lk]} != recomputed {lv}')
    f = raw.get((r['cond'], r['seed']))
    if f is None:
        stop(f'{where}: no RESULT line')
    try:
        same = bool(f.get('dir') and os.path.realpath(f['dir']) == r['run_dir'] and float(f['acc']) == r['acc']
                    and float(f['pair_acc']) == r['pair_acc'] and f.get('data_sha') == r['data_sha'] and int(f['data_seed']) == r['data_seed']
                    and int(f['emb']) == r['emb'] and int(f['epochs']) == r['epochs'] and f.get('train_sha') == r['train_sha']
                    and f.get('sha') == r['train_sha'] and f.get('train_dirty') == 'False' and f.get('cond') == r['cond']
                    and int(f['seed']) == r['seed'])
    except (KeyError, ValueError):
        same = False
    if not same:
        stop(f'{where}: RESULT line disagrees with the row')
    if verify_files:
        ms = os.path.join(r['run_dir'], 'model_state')
        if file_sha(os.path.join(ms, 'best+model.pt')) != r['model_sha256'] or file_sha(os.path.join(ms, 'config.pt')) != r['config_sha256']:
            stop(f'{where}: checkpoint / config hash changed')
        a = torch.load(os.path.join(ms, 'config.pt'), map_location='cpu')
        ns = argparse.Namespace(**a)
        if (cond_of(ns) != r['cond'] or int(ns.seed) != r['seed'] or int(ns.embed_dim) != r['emb'] or int(ns.epoch) != r['epochs']
                or int(ns.num_heads) != r['heads'] or int(ns.xp_data_seed) != r['data_seed'] or ns.xp_data_sha != r['data_sha']):
            stop(f'{where}: config.pt disagrees with the row')


def judge(an, rows, raw, reg=None, verify_files=True):
    """registered verdicts (prereg section 6). Every inconsistency raises STOP (caught by main -> exit 3)."""
    nd = check_analytic(an)
    if not an['protocol_valid']:
        stop('analytic controls do not validate the protocol: ' + str({k: v['label'] for k, v in an['refs'].items()}))
    keys = sorted((r.get('cond'), r.get('seed')) for r in rows)
    want = sorted((c, sd) for c in 'FML' for sd in SEEDS_REG)
    if keys != want:
        stop(f'rows {keys} != {want}')
    if sorted(raw) != want:
        stop(f'raw.txt RESULT keys {sorted(raw)} != {want}')
    for r in rows:
        check_row(r, raw, reg, nd, verify_files)
    if len({r['data_sha'] for r in rows}) != 1 or len({r['train_sha'] for r in rows}) != 1 or len({r['eval_sha'] for r in rows}) != 1:
        stop('rows from different data / training / evaluation commits')
    if len({r['run_dir'] for r in rows}) != 15 or len({r['model_sha256'] for r in rows}) != 15:
        stop('run folders / checkpoints are not 15 distinct')
    R = {(r['cond'], r['seed']): r for r in rows}
    F = [R[('F', sd)] for sd in SEEDS_REG]
    nlearn = sum(r['learned'] for r in F)
    ndet = sum(r['learned'] and r['label'] == 'detected' for r in F)
    ndet_abs = sum(r['learned'] and r['label_abs'] == 'detected (abs)' for r in F)
    ml = {c: [R[(c, sd)]['label'] for sd in SEEDS_REG] for c in 'ML'}
    if any(lb != 'no change' for c in 'ML' for lb in ml[c]):
        stop(f'M / L query-path readings are not exactly zero: {ml}')
    out = {'F_learned': f'{nlearn}/5', 'F_learned_and_detected': f'{ndet}/5', 'F_learned_and_detected_abs': f'{ndet_abs}/5',
           'M_labels': ml['M'], 'L_labels': ml['L'], 'L_learned': f"{sum(R[('L', sd)]['learned'] for sd in SEEDS_REG)}/5",
           'L_outside_query_seeds': [sd for sd in SEEDS_REG if R[('L', sd)]['learned'] and R[('L', sd)]['report'].get('l_late_path_changes')]}
    if nlearn < 4:
        out['verdict'] = 'F learned the task in fewer than 4/5 seeds: the trained-model validation of the protocol is not possible (analytic result only)'
    elif ndet >= 4:
        out['verdict'] = f'detected in {ndet}/5 registered F seeds (learned and detected); abs {ndet_abs}/5'
    elif ndet_abs >= 4:
        out['verdict'] = f'only the magnitude readings met the preregistered criteria (signed {ndet}/5, abs {ndet_abs}/5)'
    else:
        out['verdict'] = f'learned, but the composite directional criterion was not met (signed {ndet}/5, abs {ndet_abs}/5)'
    for c in 'FML':
        out[f'{c}_acc'] = [R[(c, sd)]['acc'] for sd in SEEDS_REG]
        out[f'{c}_pair_acc'] = [R[(c, sd)]['pair_acc'] for sd in SEEDS_REG]
    for a_, b_ in (('F', 'L'), ('F', 'M')):
        out[f'{a_}-{b_}_pair_acc_by_seed'] = [R[(a_, sd)]['pair_acc'] - R[(b_, sd)]['pair_acc'] for sd in SEEDS_REG]
    dd = [100 * (R[('F', sd)]['acc'] - R[('L', sd)]['acc']) for sd in SEEDS_REG]
    mean_dd = float(np.mean(dd))
    npos, nneg = sum(x > 0 for x in dd), sum(x < 0 for x in dd)
    out['F-L_acc_pp'] = dict(by_seed=dd, mean=mean_dd, reference_5seed_rule=('better' if mean_dd >= 0.5 and npos >= 4 else
                                                                            'worse' if mean_dd <= -0.5 and nneg >= 4 else 'no clear difference'))
    return out


def require_registered():
    reg = git('rev-parse', '--short=9', f'{REG_TAG}^{{commit}}')
    head = git('rev-parse', '--short=9', 'HEAD')
    if reg is None or head != reg or code_dirty():
        stop(f'code is not the registered commit (tag {REG_TAG}: {reg}; HEAD {head}; dirty {code_dirty()})')
    return reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analytic', action='store_true')
    ap.add_argument('--data_seed', type=int, default=DATA_SEED_REG)
    ap.add_argument('--ckpt')
    ap.add_argument('--npairs', type=int)
    ap.add_argument('--out')
    ap.add_argument('--summarize', nargs='+', help='analytic.json raw.txt row1.json ...')
    ap.add_argument('--require_registered', action='store_true')
    a = ap.parse_args()
    code = 0
    try:
        if a.require_registered:
            r = {'registered': require_registered()}
        elif a.analytic:
            r = analytic(a.data_seed, a.npairs or NPAIRS_REG)
            code = 0 if r['protocol_valid'] else 3
        elif a.ckpt:
            r = eval_ckpt(a.ckpt, a.npairs)
            code = 0 if r['gates_pass'] else 2
        elif a.summarize:
            reg = require_registered()
            an = loads_strict(open(a.summarize[0]).read())
            raw = parse_raw(a.summarize[1])
            r = judge(an, [loads_strict(open(p).read()) for p in a.summarize[2:]], raw, reg=reg)
        else:
            ap.error('one mode')
    except RuntimeError as e:
        if not str(e).startswith('STOP'):
            raise
        r, code = {'verdict': str(e)}, 3
    s = json.dumps(r, indent=1, sort_keys=True, allow_nan=False)
    if a.out:
        with open(a.out, 'w') as f:
            f.write(s + '\n')
    print(s)
    sys.exit(code)


if __name__ == '__main__':
    main()
