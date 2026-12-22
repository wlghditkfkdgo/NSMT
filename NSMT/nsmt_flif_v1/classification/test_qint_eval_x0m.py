"""MODI 2026-12-23 (qa24 = X0-M + N64 paired decomposition; revised after Codex plan audit BA): tests of qint_eval_x0m's query
constructions (masks, R / N / C, rotation inside I with the N / R fallback, random subsets, natural rows), the spike / membrane / query
check of a captured forward, the mask statistics with degenerate rows, per-beat score sums, Spearman / additivity with undefined cases,
the qa19 reproduction comparison, row checks with recomputed derived relations, the npz re-check, the shard layout of load() and the
reading rules, on hand-made tensors / rows (CPU). The fake rows are mathematically consistent (pair margins = condition margin - mean of
the reference draws; per-beat arrays that add up to the row). Expected values are written by hand. usage: python -I -B test_qint_eval_x0m.py"""
import copy
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qint_eval as Q  # noqa: E402
import qint_eval_x0m as X  # noqa: E402

NPASS = 0


def ok(cond, msg):
    global NPASS
    if not cond:
        raise AssertionError(msg)
    NPASS += 1


def stops(f, why):
    try:
        f()
    except RuntimeError as e:
        ok(str(e).startswith('STOP'), f'{why}: {e}')
        return
    ok(False, f'{why}: did not stop')


def t64(x):
    return torch.tensor(x, dtype=torch.float64)


def row1(x):
    """[dh] -> [1, 1, dh] (one beat, one head)"""
    return t64(x)[None, None]


# 1. masks: I = same spike, J = changed, nat = the whole head keeps its spikes
s, s2 = row1([1., 0., 0., 1.]), row1([1., 1., 0., 1.])
I, J, nat = X.masks(s, s2)
ok(I.tolist() == [[[True, False, True, True]]] and J.tolist() == [[[False, True, False, False]]] and nat.tolist() == [[False]], 'masks')
ok(X.masks(s, s.clone())[2].tolist() == [[True]], 'natural head when no spike changes')

# 2. R and C: exact values, each subset from its own source
q, q2 = row1([3., 4., 0., 1.]), row1([6., 8., 1., 1.5])
R, Cc = X.mix(I, q2, q), X.mix(I, q, q2)
ok(R.tolist() == [[[6., 4., 1., 1.5]]] and Cc.tolist() == [[[3., 8., 0., 1.]]], f'R / C {R} {Cc}')
ok(torch.equal(R[J], q[J]) and torch.equal(Cc[I], q[I]), 'R keeps J, C keeps I (bitwise)')

# 3. N: norm matched inside I only; J exact; head norm = ||q||; a whole-head renormalisation of R would move J (why N is defined so)
N, cl = X.norm_inside(q, q2, I)
nI, n2I = math.sqrt(9 + 0 + 1), math.sqrt(36 + 1 + 2.25)
want = [6. * nI / n2I, 4., 1. * nI / n2I, 1.5 * nI / n2I]
ok(all(abs(a - b) < 1e-12 for a, b in zip(N[0, 0].tolist(), want)), f'N values {N} {want}')
ok(N[0, 0, 1].item() == 4. and abs(float(N.norm()) - float(q.norm())) < 1e-12, 'N: J exact, head norm kept')
whole = R * (q.norm(dim=-1, keepdim=True) / R.norm(dim=-1, keepdim=True))
ok(whole[0, 0, 1].item() != 4., 'whole-head renormalisation moves the J channel')
ok(not any(bool(v.any()) for v in cl.values()), 'no degenerate row here')
Ie = torch.zeros_like(I)
Ne, cl = X.norm_inside(q, q2, Ie)
ok(torch.equal(Ne, q) and bool(cl['empty'].all()) and not bool(cl['same'].any() or cl['zero'].any()), 'N with I empty = q, counted as empty')
q3 = X.mix(I, q, q2)                      # q'_I == q_I
Ns, cl = X.norm_inside(q, q3, I)
ok(torch.equal(Ns, q) and bool(cl['same'].all()) and not bool(cl['empty'].any() or cl['zero'].any()), "N with q'_I == q_I = q, counted as same")
qz = row1([0., 4., 0., 0.])               # ||q_I|| = 0
Nz, cl = X.norm_inside(qz, q2, I)
ok(torch.equal(Nz, qz) and bool(cl['zero'].all()), 'N with a zero-size subvector = q, counted as zero')
Nz2, cl = X.norm_inside(q, row1([0., 8., 0., 0.]), I)
ok(torch.equal(Nz2, q) and bool(cl['zero'].all()), "N with ||q'_I|| = 0 = q, zero")

# 4. rotation inside I: I-angle = angle(q_I, q'_I), size ||q_I|| (rI) or ||q'_I|| (rIR), J exact; non-rotatable rows take the fallback
g = torch.Generator().manual_seed(5)
u = torch.randn(q.shape, generator=g, dtype=torch.float64)
qa, qb = row1([1., 2., 3., 4., .5]), row1([1.5, 2., 2., 4.5, -1.])
Ia = row1([1., 1., 0., 1., 1.]).bool()
qNa, _ = X.norm_inside(qa, qb, Ia)
qRa = X.mix(Ia, qb, qa)
x, no = X.rotate_inside(qa, qb, Ia, torch.randn(qa.shape, generator=g, dtype=torch.float64), 'q', qNa)
ang = lambda a, b: math.degrees(math.acos(float((a * b).sum() / (a.norm() * b.norm()))))   # noqa: E731
m_ = Ia[0, 0]
ok(not bool(no.any()) and x[0, 0, 2].item() == 3. and abs(float(x[0, 0][m_].norm()) - float(qa[0, 0][m_].norm())) < 1e-12, f'rI: J exact, I-size {x}')
ok(abs(ang(x[0, 0][m_], qa[0, 0][m_]) - ang(qb[0, 0][m_], qa[0, 0][m_])) < 1e-6, 'rI: I-angle matched')
ok(abs(float(x.norm()) - float(qa.norm())) < 1e-12, 'rI: head norm kept')
uu = torch.randn(qa.shape, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
y, _ = X.rotate_inside(qa, qb, Ia, uu, 'q2', qRa)
ok(abs(float(y[0, 0][m_].norm()) - float(qb[0, 0][m_].norm())) < 1e-12 and abs(ang(y[0, 0][m_], qa[0, 0][m_]) - ang(qb[0, 0][m_], qa[0, 0][m_])) < 1e-6,
   'rIR: size ||q_I\'||, same I-angle')
ok(abs(float(y.norm()) - float(qRa.norm())) < 1e-12, 'rIR: head norm = ||R||')
ok(torch.equal(X.rotate_inside(qa, qb, Ia, uu, 'q', qNa)[0], X.rotate_inside(qa, qb, Ia, uu.clone(), 'q', qNa)[0]), 'same draw -> same rotation')
ok(not torch.equal(X.rotate_inside(qa, qb, Ia, uu, 'q', qNa)[0], X.rotate_inside(qa, qb, Ia, -uu + 1., 'q', qNa)[0]), 'another draw -> another rotation')
I1 = row1([0., 0., 0., 0., 1.]).bool()                                   # |I| = 1 (q_I = .5, q'_I = -1): no orthogonal direction
qN1, _ = X.norm_inside(qa, qb, I1)
qR1 = X.mix(I1, qb, qa)
x1, no = X.rotate_inside(qa, qb, I1, uu, 'q', qN1)
y1, no2 = X.rotate_inside(qa, qb, I1, uu, 'q2', qR1)
ok(torch.equal(x1, qN1) and torch.equal(y1, qR1) and bool(no.all()) and bool(no2.all()), 'rI / rIR with |I| = 1: = N / R (no difference), counted')
ok(not torch.equal(qN1, qa), '|I| = 1 with a sign change: N flips q_I, so keeping q in rI would differ from N')
x0, no = X.rotate_inside(qa, qb, torch.zeros_like(Ia), uu, 'q', qa)
ok(torch.equal(x0, qa) and not bool(no.any()), 'rI with I empty = fallback (= q), not a no-orthogonal row')
x2, no = X.rotate_inside(qa, X.mix(Ia, qa, qb), Ia, uu, 'q', qa)
ok(torch.equal(x2, qa) and not bool(no.any()), "rI with q'_I == q_I = fallback (= q)")
# the rotation gate: rows decided rotatable from the inputs; a rotation that wrongly returned q there shows the full I-angle as error
angIa, _ = X.sub_angle(qa, qb, Ia)
rot = torch.ones(1, 1, dtype=torch.bool)
e_ = X.rot_check(qa, Ia, x, y, qNa, qRa, rot, angIa)
ok(e_['rI_ang'] < 1e-6 and e_['rIR_ang'] < 1e-6 and e_['rI_norm'] < 1e-12 and e_['rIR_norm'] < 1e-12 and e_['fb_ok'], f'rotation gate {e_}')
e_ = X.rot_check(qa, Ia, qa.clone(), qa.clone(), qNa, qRa, rot, angIa)
ok(e_['rI_ang'] > 1. and e_['rI_ang'] > X.TOL_ANG, f'a rotation that returned q on a rotatable row fails the angle gate {e_}')
e_ = X.rot_check(qa, I1, qa.clone(), y1, qN1, qR1, torch.zeros(1, 1, dtype=torch.bool), X.sub_angle(qa, qb, I1)[0])
ok(not e_['fb_ok'], 'non-rotatable row that keeps q instead of N fails the fallback gate')

# 5. rotate_full reproduces qint_eval.rotate bitwise with the same draw
ga, gb = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
qm = torch.randn(64, 8, 48, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
qm2 = qm + .1 * torch.randn(64, 8, 48, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
qm2[3] = qm[3]
ud = torch.randn(qm.shape, generator=ga, dtype=torch.float64)
ok(torch.equal(X.rotate_full(qm, qm2, ud), Q.rotate(qm, qm2, gb)), 'rotate_full = qint_eval.rotate (same draw)')

# 6. random subsets: |subset| = cnt, outside unchanged bitwise, change norm = target; zero count / target keeps q
gs = torch.Generator().manual_seed(4)
cnt = torch.tensor([[3, 0]])
qq, qq2 = t64([[[1., 2., 3., 4., 5.], [1., 1., 1., 1., 1.]]]), t64([[[2., 3., 1., 6., 5.], [2., 2., 2., 2., 2.]]])
tgt = t64([[[2.], [1.]]])
out, kept = X.rsub(qq, qq2, cnt, tgt, gs)
ch = (out != qq)[0, 0]
ok(int(ch.sum()) <= 3 and kept == 1 and torch.equal(out[0, 1], qq[0, 1]), f'rsub counts {out} {kept}')
ok(abs(float((out - qq)[0, 0].norm()) - 2.) < 1e-12, 'rsub change norm = target')
out2, _ = X.rsub(qq, qq2, cnt, tgt, torch.Generator().manual_seed(4))
ok(torch.equal(out, out2), 'rsub reproducible')
out3, kept3 = X.rsub(qq, qq, cnt, tgt, torch.Generator().manual_seed(4))
ok(torch.equal(out3, qq) and kept3 == 2, 'rsub with no change keeps q')

# 7. spike / membrane / query check of one captured forward (Codex BA P1-1)
bn = torch.nn.BatchNorm1d(6).eval()
with torch.no_grad():
    bn.running_mean.copy_(torch.tensor([.1, -.2, .3, 0., .5, -.1]))
    bn.running_var.copy_(torch.tensor([1., 2., .5, 1.5, 1., 3.]))
    bn.weight.copy_(torch.tensor([1., .5, 2., 1., -1., .7]))
    bn.bias.copy_(torch.tensor([0., .1, -.2, .3, 0., .05]))
gm = torch.Generator().manual_seed(12)
Mm = 1. + .6 * torch.randn(5, 3, 6, generator=gm)


def bnq(M_):
    return ((M_ - bn.running_mean) / torch.sqrt(bn.running_var + bn.eps) * bn.weight + bn.bias).float()


Ss = (Mm >= 1.).float()
st = X.check_neo(Mm, Ss, bnq(Mm), bn, 1.)
ok(X.neo_ok(st) and st['near'] == 0 and st['far'] == 0 and st['q_err'] < 1e-5 and st['finite'] and st['binary'], f'consistent capture {st}')
M2_ = Mm + .3 * torch.randn(5, 3, 6, generator=gm)
st = X.check_neo(M2_, Ss, bnq(M2_), bn, 1.)                                  # S2 stored wrong: the ORIGINAL spikes with the new membrane
ok(not X.neo_ok(st) and st['far'] > 0, f'wrong intervention spikes (S2 = original S) are caught {st}')
st = X.check_neo(Mm, Ss * .5 + .25, bnq(Mm), bn, 1.)
ok(not X.neo_ok(st) and not st['binary'], 'non-binary spikes are caught')
st = X.check_neo(Mm, Ss, bnq(Mm) + 1e-3, bn, 1.)
ok(not X.neo_ok(st) and st['q_err'] > 1e-4, 'q != q_bn(m) is caught')
Mn = Mm.clone()
Mn[0, 0, 0] = 1. - 1e-7
Sn = (Mn >= 1.).float()
Sn[0, 0, 0] = 1.
st = X.check_neo(Mn, Sn, bnq(Mn), bn, 1.)
ok(X.neo_ok(st) and st['near'] == 1 and st['far'] == 0, f'a spike within 1e-5 of theta is counted, not failed {st}')
Mf = Mm.clone()
Mf[1, 1, 1] = float('nan')
ok(not X.check_neo(Mf, Ss, bnq(Mm), bn, 1.)['finite'], 'non-finite membrane is caught')

# 8. mask statistics with degenerate rows (Codex BA P1-2: q = (0, 1), q' = (1, 2), I = first channel -> the I-angle is undefined)
gq = torch.Generator().manual_seed(11)
qd = torch.randn(1, 8, 48, generator=gq).double()
qd2 = (qd + .05 * torch.randn(1, 8, 48, generator=gq).double()).float().double()
Id = torch.ones(1, 8, 48, dtype=torch.bool)
qd[0, 0, 0], qd2[0, 0, 0] = 0., 1.                                          # head 0: I = channel 0 only, ||q_I|| = 0
qd[0, 0, 1], qd2[0, 0, 1] = 1., 2.
Id[0, 0] = False
Id[0, 0, 0] = True
Id[0, 1] = False                                                            # head 1: |I| = 1 with a non-zero q_I -> no orthogonal direction
Id[0, 1, 5] = True
Id[0, 2] = False                                                            # head 2: I empty
qd2[0, 3] = qd[0, 3]                                                        # head 3: natural and unchanged (same)
sd = torch.zeros(1, 8, 48, dtype=torch.float64)
Ib, Jb, natb = X.masks(sd, (~Id).double())
ok(torch.equal(Ib, Id) and natb.tolist() == [[False, False, False, True, True, True, True, True]], 'degenerate example masks')
ok(math.isnan(float(Q.angle_deg(qd * Ib, qd2 * Ib)[0, 0])), 'the raw I-angle of the zero-size row is NaN (what the old sum included)')
qNd_, cls = X.norm_inside(qd, qd2, Ib)
qNd = Q.f32(qNd_)
ok(torch.equal(qNd[0, 0], qd[0, 0]) and bool(cls['zero'][0, 0]) and bool(cls['empty'][0, 2]) and bool(cls['same'][0, 3]), 'N keeps q on zero / empty / same rows')
qRd = X.mix(Ib, qd2, qd)
xs, noo = [], []
for i in range(3):
    ui = torch.randn(1, 8, 48, generator=torch.Generator().manual_seed(20 + i), dtype=torch.float64)
    xx, no = X.rotate_inside(qd, qd2, Ib, ui, 'q', qNd)
    xs.append(Q.f32(xx))
    noo.append(no[..., 0])
ok(torch.equal(xs[0][0, 1], qNd[0, 1]) and all(bool(nn_[0, 1]) for nn_ in noo), 'head 1: rI = N, no-orthogonal in every draw')
cqd = {c: qd for c in X.QCHG}
cqd.update(raw=qd2, R=qRd, N=qNd, Hr=X.mix(natb[..., None], qd2, qd), rI0=xs[0], rI1=xs[1], rI2=xs[2])
mk = X.mask_block(qd, qd2, Ib, Jb, natb, cls, noo, 0, 0, cqd)
X.check_mask(mk, 1, 'degenerate example')
ok(mk['angI_n'] == 6 and math.isfinite(mk['angI_sum']) and mk['I_zero'] == 1 and mk['I_empty'] == 1 and mk['I_same'] == 1
   and mk['I_one'] == 1 and mk['noorth'] == [1, 1, 1] and mk['noorth_union'] == 1, f'degenerate counts {mk}')
ok(mk['qchg']['R'] == 8 - 1 - 1 and mk['nat'] == 5 and mk['nat_chg'] == 4 and mk['qchg']['Hr'] == 4, f'row changes {mk["qchg"]["R"]} {mk["nat_chg"]}')
ok(mk['angJ_n'] == 3 and mk['nJ'] == 47 + 47 + 48, f'J rows / channels {mk["angJ_n"]} {mk["nJ"]}')
json.dumps(mk)
mk2 = dict(mk, angI_sum=float('nan'))
stops(lambda: X.check_mask(mk2, 1, 'nan'), 'a NaN angle sum stops')

# 9. per-beat sums of the score quantities equal qint_eval.score_block's pooled values (binary keys -> ties)
gk = torch.Generator().manual_seed(7)
T_, n_, H_, N_, d_h = 2, 5, 3, 6, 4
Kb = (torch.rand(T_, n_, H_, N_, d_h, generator=gk) < .4).double()
Vb = (torch.rand(T_, n_, H_, N_, d_h, generator=gk) < .4).double()
Kb[:, 0, 0, 1] = Kb[:, 0, 0, 0]                                          # an exact tie
qs = torch.randn(n_, H_, d_h, generator=gk, dtype=torch.float64)
qs2 = qs + .3 * torch.randn(n_, H_, d_h, generator=gk, dtype=torch.float64)
Bt = .2 * torch.randn(H_, N_, generator=gk, dtype=torch.float64)
for bias in (torch.zeros_like(Bt), Bt):
    pb = X.score_beat(qs, qs2, Kb, bias, .5)
    sb = Q.score_block(qs, qs2, Kb, Vb, bias, .5)
    ok(all(int(pb[k].sum()) == sb[k] for k in X.BEAT_INT) and abs(float(pb['cen_sum'].sum()) - sb['cen_sum']) < 1e-12,
       f'per-beat totals = pooled {[(k, int(pb[k].sum()), sb[k]) for k in ("rev", "pairs", "top1_ch")]}')
    ok(pb['rev'].shape == (n_,) and pb['rev'].dtype == torch.long, 'per-beat shape / integer type')

# 10. natural rows: the score block on the gathered rows equals the change sums of the full block when the other rows are unchanged
natm = torch.tensor([[True, False, True], [False, False, True], [True, True, True], [False, False, False], [True, False, False]])
qc = torch.where(natm[..., None], qs2, qs)
full = Q.score_block(qs, qc, Kb, Vb, Bt, .5)
qa_, qc_, Ks, Vs, Bs = X.nat_rows(natm, qs, qs2, Kb, Vb, Bt)
part = Q.score_block(qa_, qc_, Ks, Vs, Bs, .5)
ok(part['rows'] == T_ * int(natm.sum()) and part['rev'] == full['rev'] and part['top1_ch'] == full['top1_ch'] and part['newtie'] == full['newtie']
   and abs(part['cen_sum'] - full['cen_sum']) < 1e-12 and abs(part['zrel_sum'] - full['zrel_sum']) < 1e-12, f'natural rows {part} {full}')
e0 = X.nat_rows(torch.zeros_like(natm), qs, qs2, Kb, Vb, Bt)
pe0 = Q.score_block(*e0[:2], e0[2], e0[3], e0[4], .5)
ok(pe0['rows'] == 0 and pe0['rev'] == 0 and pe0['cen_sum'] == 0., f'no natural row {pe0}')

# 11. Spearman with average ranks; invalid denominators excluded and counted; undefined -> 'NA'; unexpected NaN stops
sp = X.spearman([1, 2, 3, 4], [10, 20, 30, 40])
ok(abs(sp['rho'] - 1.) < 1e-12 and sp['defined'] and sp['n'] == 4 and sp['n_excl'] == 0, f'spearman +1 {sp}')
ok(abs(X.spearman([1, 2, 3, 4], [4, 3, 2, 1])['rho'] + 1.) < 1e-12, 'spearman -1')
sp = X.spearman([1, 1, 1], [1, 2, 3])
ok(sp['defined'] is False and sp['rho'] == 'NA', f'constant side undefined -> NA {sp}')
sp = X.spearman([1, float('nan'), 3, 4, 5], [1, 2, 3, 4, 6], [True, False, True, True, True])
ok(sp['n'] == 4 and sp['n_excl'] == 1 and sp['defined'], f'invalid-denominator observation excluded and counted {sp}')
stops(lambda: X.spearman([1, float('nan'), 3, 4], [1, 2, 3, 4]), 'unexpected NaN among the valid observations')
ok(X.spearman([1, 2], [1, 2])['rho'] == 'NA', 'fewer than 3 observations -> NA')
ok(X.rank_avg(np.array([3., 1., 3., 2.])).tolist() == [3.5, 1., 3.5, 2.], 'average ranks')
rng = np.random.default_rng(3)
a_, b_ = rng.normal(size=200), rng.normal(size=200)
b_[:50] = a_[:50]
a_[10:20] = 0.
try:
    from scipy.stats import spearmanr
    ok(abs(X.spearman(a_, b_)['rho'] - spearmanr(a_, b_)[0]) < 1e-12, 'spearman = scipy')
except ImportError:
    ok(True, 'scipy missing')
ad = X.additivity(np.array([1., 2., 3., 4.]), np.array([1., 1., 1., 1.]), np.array([0., 1., 2., 2.]))
ok(abs(ad['rms_resid'] - .5) < 1e-15 and abs(ad['rms_full'] - math.sqrt(7.5)) < 1e-15 and abs(ad['ratio'] - .5 / math.sqrt(7.5)) < 1e-15
   and ad['defined'], f'additivity by hand {ad}')
ad0 = X.additivity(np.zeros(4), np.zeros(4), np.ones(4))
ok(ad0['ratio'] == 'NA' and ad0['defined'] is False and ad0['rms_resid'] == 1., f'rms(full) = 0 -> NA {ad0}')

# 12. qa19 comparison is exact and type-sensitive
ok(X.repro_diff({'a': [1, 2.5], 'b': {'c': 0}}, {'a': [1, 2.5], 'b': {'c': 0}}) == [], 'equal')
ok(len(X.repro_diff({'a': [1, 2.5000001]}, {'a': [1, 2.5]})) == 1, 'a float differs')
ok(len(X.repro_diff({'a': 1.0}, {'a': 1})) == 1, 'int vs float differs')
ok(len(X.repro_diff({'a': 1}, {'a': 1, 'b': 2})) == 1, 'missing key')
ok({'result_sha256', 'model_sha256', 'config_sha256'} <= set(X.QA19_GATES + ('result_sha256', 'model_sha256', 'config_sha256'))
   and set(X.QA19_QS) == {'raw', 'nc', 'rand0', 'rand1', 'rand2'}, 'qa19 view covers the hashes and the rand blocks')

# ------------------------------------------------------------------------------------------- complete rows (check_row, load, readings)
REG = 'abc123def'
HEX = 'ab' * 32
NS = 4
SE0 = .001                                     # dmargin_se of every fake F condition
DELTA = SE0 * math.sqrt(3.)                    # per-beat pattern amplitude: std(ddof 1) of +-DELTA over 4 beats / 2 = SE0
PAT_A, PAT_B = np.array([1., -1., 1., -1.]), np.array([1., 1., -1., -1.])     # conditions / reference draws
PSE = SE0 * math.sqrt(2.)                      # SE of the paired margin: (PAT_A - PAT_B) DELTA = [0, -2, 2, 0] DELTA
ENV = dict(gpu='fake', cuda='11.3', torch='1.12.0', cudnn='8302', numpy='1.26.4', python='3.10')


def sblock(rows, cen=0., rev=0, top1=0, zero=False):
    if zero:
        return dict(rows=rows, cen_sum=0., cen_n=rows, cang_sum=0., cang_n=rows, pairs=10 * rows, rev=0, rev_robust=0, newtie=0, top1_n=rows,
                    top1_ch=0, zang_sum=0., zang_n=rows, zrel_sum=0., zrel_n=rows)
    return dict(rows=rows, cen_sum=cen * rows, cen_n=rows, cang_sum=2. * rows, cang_n=rows, pairs=10 * rows, rev=rev, rev_robust=rev, newtie=0,
                top1_n=rows, top1_ch=top1, zang_sum=1. * rows, zang_n=rows, zrel_sum=.1 * rows, zrel_n=rows)


def qblock(nq, zero=False):
    if zero:
        return dict(n=nq, ang_sum=0., ang_n=nq, nrel_sum=0., nrel_max=0., zero=0)
    return dict(n=nq, ang_sum=1. * nq, ang_n=nq, nrel_sum=1e-9 * nq, nrel_max=1e-8, zero=0)


def prow(n, dz=0., nflip=0, dm=0., zero=False):
    if zero:
        return dict(dz=0., dz_rel=0., flip=0., n_flip=0, n_flip_notie=0, n=n, dmargin=0., dmargin_se=0., dce=0., df1=0.)
    return dict(dz=dz * 3, dz_rel=dz, flip=nflip / n, n_flip=nflip, n_flip_notie=nflip, n=n, dmargin=dm, dmargin_se=SE0, dce=.001, df1=0.)


def mblock(n, nat, nJ, zero=False):
    hr, ch = n * 8, n * 8 * 48
    if zero:
        return dict(head_rows=hr, ch=ch, nJ=0, nat=hr, nat_chg=0, I_empty=0, I_same=hr, I_zero=0, I_one=0, noorth=[0, 0, 0], noorth_union=0,
                    rsubI_keep=hr, rsubJ_keep=hr, chI_chg=0, chJ_chg=0, dqI_sum=0., dqJ_sum=0., angI_sum=0., angI_n=hr, angJ_sum=0., angJ_n=0,
                    qchg={c: 0 for c in X.QCHG})
    qchg = {c: hr for c in X.QCHG}
    qchg.update(C=hr - nat if nJ else 0, Hr=nat, Hn=nat)
    return dict(head_rows=hr, ch=ch, nJ=nJ, nat=nat, nat_chg=nat, I_empty=0, I_same=0, I_zero=0, I_one=0, noorth=[0, 0, 0], noorth_union=0,
                rsubI_keep=0, rsubJ_keep=nat, chI_chg=ch - nJ, chJ_chg=nJ, dqI_sum=1., dqJ_sum=.5 if nJ else 0., angI_sum=5. * hr, angI_n=hr,
                angJ_sum=30. * (hr - nat) if nJ else 0., angJ_n=hr - nat if nJ else 0, qchg=qchg)


def spread(total, n):
    """non-negative integers [n] adding up to total, as even as possible (non-zero on min(n, total) beats)"""
    base, rem = divmod(int(total), n)
    return np.array([base + 1] * rem + [base] * (n - rem), dtype=np.int64)


def make_arrays(r):
    """per-beat arrays consistent with a fake F row (n divisible by 4; fix1: the patterns are tiled and scaled so that the per-beat
    SE stays SE0 and the paired SE PSE at any such n -- n = 4 gives the same values as before)"""
    n = r['n']
    assert n % 4 == 0
    amp = SE0 * math.sqrt(n - 1)
    pa, pb = np.resize(PAT_A, n), np.resize(PAT_B, n)
    F = {'ti': np.arange(n, dtype=np.int64)}
    for fk in X.FKS:
        for k in Q.SRC:
            rr = r['fam'][fk][str(k)]
            A = {}
            for c in X.BEATC:
                for x in X.BEAT_INT:
                    A[f'{c}:{x}'] = spread(sum(p['s'][c][x] for p in rr['pos'].values()), n)
                A[f'{c}:cen_sum'] = np.full(n, sum(p['s'][c]['cen_sum'] for p in rr['pos'].values()) / n)
            for c in ('nc', 'N'):
                A[f'{c}:zrel'] = np.linspace(.1, .4, n) * k
                A[f'{c}:zcom'] = np.linspace(.4, .1, n)
            A['dqI'], A['dqJ'], A['z0'] = np.linspace(.2, .5, n) + k, np.full(n, .05), np.full(n, 3.)
            for x in ('nJ', 'nat'):
                A[x] = spread(sum(p['mask'][x] for p in rr['pos'].values()), n)
            for c in X.PCOND:
                A[f'{c}:dm'] = rr['P'][c]['dmargin'] + amp * (pb if c in X.RI + X.RIR else pa)
                f_ = np.zeros(n, dtype=np.int8)
                f_[rr['flips'][c]] = 1
                A[f'{c}:flip'] = f_
            for nm, v in A.items():
                F[f'{fk}|{k}|{nm}'] = v.astype(X.npz_dtype(nm))
    return F


def make_row(mdl, pe, seed, n=NS, spec=None):
    """a complete valid X0-M row with consistent derived fields; spec[(name, fk, cond)] / spec[(name, cond)] / spec[(name,)] overrides
    F values (names: cen rev top1 dz flip dm nat nJ flips)."""
    spec = spec or {}

    def g(name, fk, c, d):
        for kk in ((name, fk, c), (name, c), (name,)):
            if kk in spec:
                return spec[kk]
        return d
    M = mdl == 'M'
    rows_s, nq = 4 * n * 8, n * 8
    suite, sha = Q.PARTS[(mdl, pe, Q.part_of(seed))]
    fam, pair, natb = {}, {}, {}
    for fk in X.FKS:
        src = {}
        for k in Q.SRC:
            pos = {}
            for t in range(k + 1, Q.NTOK):
                mk = mblock(n, g('nat', fk, None, n * 8 - 2), g('nJ', fk, None, 3), zero=M)
                nn = mk['nat']
                pos[str(t)] = dict(lag=t - k, mask=mk,
                                   q={c: qblock(nq if c in X.SC_FULL else nn, zero=M) for c in X.SCOND},
                                   s={c: sblock(rows_s if c in X.SC_FULL else 4 * nn, g('cen', fk, c, .02), g('rev', fk, c, 1), g('top1', fk, c, 1), zero=M)
                                      for c in X.SCOND})
            P = {c: prow(n, g('dz', fk, c, .02), g('flip', fk, c, 1), g('dm', fk, c, -.01), zero=M) for c in X.PCOND}
            fl = {c: [] if M else sorted(g('flips', fk, c, list(range(P[c]['n_flip'])))) for c in X.PCOND}
            pr = {c: dict(mean=0., se=0.) if M else dict(mean=P[c]['dmargin'] - sum(P[x]['dmargin'] for x in X.REF[c]) / 3, se=PSE)
                  for c in ('N', 'R')}
            tn = sum(p['mask']['nat'] for p in pos.values())
            tc = sum(p['mask']['nat_chg'] for p in pos.values())
            src[str(k)] = dict(S=[k - 1, k], r=k, tok_change=.5, pos=pos, P=P, flips=fl, pair=pr, nat_beats=min(n, tn), natchg_beats=min(n, tc))
        fam[fk] = src
        pair[fk] = {c: dict(mean=0., se=0.) if M else dict(mean=sum(src[str(k)]['pair'][c]['mean'] for k in Q.SRC) / 7, se=PSE) for c in ('N', 'R')}
        natb[fk] = dict(any=max(v['nat_beats'] for v in src.values()), chg=max(v['natchg_beats'] for v in src.values()))
    gates = {k: 0. for k in X.GKEYS}
    gates.update(base_metric_dev=1e-7, z_recon_maxabs=1e-6, z_max=1., decomp_maxabs=1e-6, decomp_N_maxabs=1e-6, q_from_memd_maxabs=1e-6, q_max=10.,
                 int_q_from_memd_maxabs=1e-6, int_q_max=10., nc_norm_relerr_max=1e-8, N_norm_relerr_max=1e-8, n_test_all=32833, n_fit=8192,
                 spk_mem_near=0, spk_mem_far=0, int_n_checked=14, int_spk_mem_near=2, int_spk_mem_far=0)
    r = dict(key=[mdl, pe, seed], suite=suite, cond=Q.COND[mdl], ckpt_sha=sha, result_sha256=HEX, model_sha256=HEX, config_sha256=HEX,
             eval_sha=REG, backend=Q.BACKEND, env=dict(ENV), n=n, ti_sha256=X.ti_sha(np.arange(n)), sigma=.1, theta=1., gates=gates,
             base=dict(q_norm=[1.] * 11), fam=fam, pair=pair, nat_beats=natb, joint={},
             joint_npz=dict(path='', sha256='') if M else dict(path=os.path.relpath(X.npz_path((mdl, pe, seed)), X.HERE), sha256=HEX), time_s=1.)
    if not M:
        r['joint'] = X.joint_summary(X.nested(make_arrays(r)))
    return r


RF, RM = make_row('F', 0, 42), make_row('M', 1, 7)
KF, KM = ('F', 0, 42), ('M', 1, 7)
X.check_row(RF, KF, NS, REG)
X.check_row(RM, KM, NS, REG)
ok(True, 'valid F and M rows pass')
ok(X.m_zero(RM) and not X.m_zero(RF), 'M zero detector')
AF = make_arrays(RF)
X.check_npz(RF, AF, NS)
ok(True, 'the per-beat arrays of the fake F row pass the npz re-check')
ok(abs(RF['fam']['bump0.3']['1']['pair']['N']['mean']) < 1e-15, 'the fixture is consistent: equal margins -> paired margin 0')


def mut(base, key, f, why):
    r = copy.deepcopy(base)
    f(r)
    stops(lambda: X.check_row(r, key, NS, REG), why)


P0 = lambda r: r['fam']['bump0.3']['1']['P']['N']                         # noqa: E731
M0 = lambda r: r['fam']['bump0.3']['1']['pos']['2']['mask']               # noqa: E731
S0 = lambda r: r['fam']['bump0.3']['1']['pos']['2']['s']                  # noqa: E731
SR = lambda r: r['fam']['bump0.3']['1']                                    # noqa: E731
mut(RF, KF, lambda r: r.update(eval_sha='stale'), 'stale eval sha')
mut(RF, KF, lambda r: r['gates'].update(mask_iso=1.), 'mask isolation gate')
mut(RF, KF, lambda r: r['gates'].update(fallback_same=1.), 'non-rotatable rows != N / R gate')
mut(RF, KF, lambda r: r['gates'].update(qa19_repro=1.), 'qa19 reproduction gate')
mut(RF, KF, lambda r: r['gates'].update(spk_mem_far=1), 'spike / membrane disagreement (original)')
mut(RF, KF, lambda r: r['gates'].update(int_spk_mem_far=1), 'spike / membrane disagreement (intervention)')
mut(RF, KF, lambda r: r['gates'].update(int_spk_binary=1.), 'non-binary intervention spikes')
mut(RF, KF, lambda r: r['gates'].update(neo_finite=1.), 'non-finite capture')
mut(RF, KF, lambda r: r['gates'].update(int_n_checked=13), 'an intervention forward not checked')
mut(RF, KF, lambda r: r['gates'].update(int_q_from_memd_maxabs=1.), 'intervention q != q_bn(m)')
mut(RF, KF, lambda r: r['gates'].update(N_norm_relerr_max=1e-4), 'N norm tolerance')
mut(RF, KF, lambda r: r['gates'].update(rIR_ang_err_max_deg=1e-3), 'rIR angle tolerance')
mut(RF, KF, lambda r: r['gates'].update(decomp_N_maxabs=1.), 'N decomposition tolerance')
mut(RF, KF, lambda r: r['gates'].update(q_from_memd_maxabs=1.), 'q = q_bn(memd) tolerance')
mut(RF, KF, lambda r: r['gates'].pop('empty_mask'), 'missing gate')
mut(RF, KF, lambda r: r['gates'].update(spike_only_I=0.), 'the definitional spike-only gate is no longer a gate key')
mut(RF, KF, lambda r: r['env'].pop('cudnn'), 'environment record incomplete')
mut(RF, KF, lambda r: r.update(ti_sha256='x'), 'test-index hash malformed')
mut(RF, KF, lambda r: M0(r).update(nat=M0(r)['head_rows'] + 1), 'natural rows > head rows')
mut(RF, KF, lambda r: (M0(r).update(nJ=0, chJ_chg=0, dqJ_sum=0., angJ_n=0, angJ_sum=0.), M0(r)['qchg'].update(C=0)),
    'no changed spike but non-natural rows')
mut(RF, KF, lambda r: (M0(r).update(nat=0, nat_chg=0, nJ=1, chJ_chg=1, rsubJ_keep=0), M0(r)['qchg'].update(Hr=0, Hn=0)),
    'non-natural rows without changed spikes')
mut(RF, KF, lambda r: M0(r).pop('noorth'), 'missing mask key')
mut(RF, KF, lambda r: M0(r).update(noorth=[0, 0]), 'noorth per draw: 3 entries')
mut(RF, KF, lambda r: M0(r).update(noorth=[2, 0, 0], noorth_union=1), 'noorth union < a draw count')
mut(RF, KF, lambda r: M0(r).update(I_one=1), '|I| = 1 rows not counted as no-orthogonal')
mut(RF, KF, lambda r: M0(r)['qchg'].update(R=M0(r)['head_rows'] - 1), 'R changed rows != rows with I non-empty and not same')
mut(RF, KF, lambda r: M0(r)['qchg'].update(Hr=0), 'Hr changed rows != natural rows changed')
mut(RF, KF, lambda r: M0(r).update(angJ_n=M0(r)['head_rows']), 'J angles on natural rows')
mut(RF, KF, lambda r: M0(r).update(chJ_chg=M0(r)['nJ'] + 1), 'changed J channels > |J|')
mut(RF, KF, lambda r: M0(r).update(dqJ_sum=0.), 'dq_J = 0 with changed J channels')
mut(RF, KF, lambda r: M0(r).update(angI_sum=180. * M0(r)['angI_n'] + 1), 'I angle sum > 180 x rows')
mut(RF, KF, lambda r: S0(r)['Hn'].update(rows=S0(r)['Hn']['rows'] + 4), 'natural score rows != 4 x natural rows')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['pos']['2']['q']['N'].update(nrel_max=.1), 'N size not kept')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['pos']['2']['q']['rand1'].update(nrel_max=.1), 'qa19 rand size not kept')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['flips'].update(N=[0, 0]), 'duplicated flip index')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['flips'].update(N=[NS]), 'flip index out of range')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['flips'].update(N=[]), 'flip list length != n_flip')
mut(RF, KF, lambda r: P0(r).update(n=NS + 1), 'prediction n')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['P'].pop('N_com'), 'missing prediction condition')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['pair'].pop('R'), 'missing R pair')
# derived relations (Codex BA P1-3): the audit's case -- equal margins but a stored paired margin of -0.001
mut(RF, KF, lambda r: SR(r)['pair']['N'].update(mean=-.001), 'source paired margin != dmargin(N) - mean dmargin(rI)')
mut(RF, KF, lambda r: SR(r)['P']['rI1'].update(dmargin=-.02), 'a reference draw margin changed without the paired margin')
mut(RF, KF, lambda r: r['pair']['bump0.3']['R'].update(mean=.003), 'family paired margin != mean of the source paired margins')
mut(RF, KF, lambda r: SR(r).update(nat_beats=NS + 1), 'natural beats > n')
mut(RF, KF, lambda r: SR(r).update(natchg_beats=SR(r)['nat_beats'] + 1), 'natural changed beats > natural beats')
mut(RF, KF, lambda r: r['nat_beats']['bump0.3'].update(any=0), 'family natural beats < a source')
mut(RF, KF, lambda r: r['joint']['bump0.3']['spearman'].pop('N_rev_absdm'), 'missing joint summary')
mut(RF, KF, lambda r: r['joint']['bump0.3']['spearman']['N_rev_absdm'].update(rho=1.5, defined=True), 'rho out of range')
mut(RF, KF, lambda r: r['joint']['bump0.3']['spearman']['N_rev_absdm'].update(rho=0., defined=False), 'undefined rho stored as a number')
mut(RF, KF, lambda r: r['joint']['bump0.3']['spearman']['N_rev_absdm'].update(rho='NA', defined=True), 'defined rho stored as NA')
mut(RF, KF, lambda r: r['joint']['bump0.3']['spearman']['N_rev_absdm'].update(n_excl=1), 'n + n_excl != observations')
mut(RF, KF, lambda r: r['joint']['bump0.3']['additivity']['N'].update(ratio=.9), 'additivity ratio != rms_resid / rms_full')
mut(RF, KF, lambda r: r['joint']['bump0.3']['additivity']['N'].update(rms_full=0.), 'additivity defined with rms_full 0')
mut(RF, KF, lambda r: r['joint']['bump0.3']['additivity'].pop('nc'), 'additivity families')
mut(RF, KF, lambda r: r.update(joint={}), 'F without joint summary')
mut(RF, KF, lambda r: r['joint_npz'].update(path='log/flif-v1-mitbih-x0m/joint/F0_seed7.npz'), 'npz path of another key')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['P']['R'].update(dmargin=1e-9), 'M margin change')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['pos']['9']['s']['rIR1'].update(zrel_sum=1e-9), 'M rIR score change')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['pos']['9']['mask'].update(dqI_sum=1e-9), 'M query change on I')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['pos']['9']['mask']['qchg'].update(rsubJ=1), 'M condition query changed a row')
mut(RM, KM, lambda r: r['fam']['bump1']['3'].update(natchg_beats=1), 'M natural changed beats')
mut(RM, KM, lambda r: r.update(joint_npz=dict(path='x', sha256=HEX)), 'M with a joint npz')


# the npz re-check (Codex BA P2-3 / P1-3): each relation broken once
def mut_npz(f, why, row=None):
    F_ = {k: v.copy() for k, v in AF.items()}
    r = copy.deepcopy(row or RF)
    f(F_, r)
    stops(lambda: X.check_npz(r, F_, NS), why)


mut_npz(lambda F_, r: F_.pop('bump0.3|1|N:dm'), 'npz: missing array')
mut_npz(lambda F_, r: F_.update(extra=np.zeros(NS)), 'npz: extra array')
mut_npz(lambda F_, r: F_.update({'bump0.3|2|N:rev': F_['bump0.3|2|N:rev'].astype(np.float64)}), 'npz: counts stored as float')
mut_npz(lambda F_, r: F_.update({'bump0.3|2|nc:dm': F_['bump0.3|2|nc:dm'].astype(np.float32)}), 'npz: margins stored as float32')
mut_npz(lambda F_, r: F_.update({'bump0.3|2|R:flip': F_['bump0.3|2|R:flip'].astype(np.int64)}), 'npz: flips not int8')
mut_npz(lambda F_, r: F_.update({'bump0.3|2|dqI': F_['bump0.3|2|dqI'][:-1]}), 'npz: shape')
mut_npz(lambda F_, r: F_['bump0.3|3|N:zrel'].__setitem__(0, np.nan), 'npz: NaN')
mut_npz(lambda F_, r: F_['bump0.3|3|dqJ'].__setitem__(0, -.1), 'npz: negative size')
mut_npz(lambda F_, r: F_['bump0.3|3|nat'].__setitem__(0, 8 * 7 + 1), 'npz: natural rows per beat above the cap')
mut_npz(lambda F_, r: F_['bump0.3|3|C:flip'].__setitem__(0, 2), 'npz: flip value 2')
mut_npz(lambda F_, r: F_.update(ti=F_['ti'] + 1), 'npz: other test indices (hash)')
mut_npz(lambda F_, r: F_['bump0.3|2|N:rev'].__setitem__(0, F_['bump0.3|2|N:rev'][0] + 1), 'npz: per-beat reversals != pooled')
mut_npz(lambda F_, r: F_['bump1|4|R:cen_sum'].__setitem__(1, F_['bump1|4|R:cen_sum'][1] + .01), 'npz: per-beat centred sums != pooled')
mut_npz(lambda F_, r: F_['bump1|4|nJ'].__setitem__(1, F_['bump1|4|nJ'][1] + 1), 'npz: per-beat |J| != mask total')
mut_npz(lambda F_, r: F_['bump1|5|N_com:flip'].__setitem__(3, 1), 'npz: flip array != flip list')
mut_npz(lambda F_, r: F_['bump1|5|N:dm'].__setitem__(0, F_['bump1|5|N:dm'][0] + .01), 'npz: per-beat margins -> dmargin')
mut_npz(lambda F_, r: (F_['bump1|6|C:dm'].__setitem__(0, F_['bump1|6|C:dm'][0] + .01), F_['bump1|6|C:dm'].__setitem__(1, F_['bump1|6|C:dm'][1] - .01)),
        'npz: same mean, other SE')
mut_npz(lambda F_, r: r['fam']['bump0.3']['2']['pair']['N'].update(se=.002), 'npz: source paired SE != recomputed')
mut_npz(lambda F_, r: r['pair']['bump1']['R'].update(se=PSE * 1.01), 'npz: family paired SE != recomputed')
mut_npz(lambda F_, r: r['joint']['bump1']['spearman']['R_cen_absdm'].update(n=0), 'npz: joint summary != recomputed')
mut_npz(lambda F_, r: r['fam']['bump0.3']['5'].update(nat_beats=1), 'npz: beats with natural rows')

# load(): strict, all 20 keys once, shard files exactly rows-shard{0..n-1}of{n} with keys i % n (verify off: no git / files)
tmp = tempfile.mkdtemp(prefix='x0m_test_')


def write_shards(rows, nsh, names=None):
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    for i in range(nsh):
        with open(os.path.join(tmp, (names or {}).get(i, f'rows-shard{i}of{nsh}.jsonl')), 'w') as fh:
            for j, r in enumerate(rows):
                if j % nsh == i:
                    fh.write(json.dumps(r) + '\n')


try:
    fullrows = [make_row(*k) for k in Q.KEYS]
    write_shards(fullrows, 1)
    stops(lambda: X.load(tmp, verify=False), 'load: n = 4 rows against the registered 4096')     # check_row uses C.NTEST_MB
    keep = X.C.NTEST_MB
    X.C.NTEST_MB = NS
    try:
        got = X.load(tmp, verify=False)
        ok([tuple(r['key']) for r in got] == list(Q.KEYS), 'load: 20 rows in the fixed order (1 shard)')
        write_shards(fullrows, 4)
        ok([tuple(r['key']) for r in X.load(tmp, verify=False)] == list(Q.KEYS), 'load: 4 shards with keys i % 4')
        write_shards(fullrows[:-1], 1)
        stops(lambda: X.load(tmp, verify=False), 'load: a missing row')
        write_shards(fullrows + fullrows[:1], 1)
        stops(lambda: X.load(tmp, verify=False), 'load: a duplicated row')
        write_shards(fullrows, 2)
        os.rename(os.path.join(tmp, 'rows-shard1of2.jsonl'), os.path.join(tmp, 'rows-shard1of4.jsonl'))
        stops(lambda: X.load(tmp, verify=False), 'load: shard files of different shard counts')
        write_shards(fullrows, 4)
        os.remove(os.path.join(tmp, 'rows-shard3of4.jsonl'))
        stops(lambda: X.load(tmp, verify=False), 'load: a shard file missing')
        write_shards(fullrows[1:] + fullrows[:1], 4)
        stops(lambda: X.load(tmp, verify=False), 'load: keys in the wrong shard (i % n)')
        write_shards(fullrows, 1)
        open(os.path.join(tmp, 'rows-extra.jsonl'), 'w').close()
        stops(lambda: X.load(tmp, verify=False), 'load: an unexpected row file')
        write_shards(fullrows, 1)
        bad = copy.deepcopy(fullrows)
        bad[3]['fam']['bump1']['2']['pair']['R']['mean'] += .01
        write_shards(bad, 1)
        stops(lambda: X.load(tmp, verify=False), 'load: derived relation re-checked at the summary')
    finally:
        X.C.NTEST_MB = keep
finally:
    shutil.rmtree(tmp)
stops(lambda: X.check_shards(4, 4), 'shard index >= nshard')
stops(lambda: X.check_shards(0, 5), 'nshard > 4')
stops(lambda: X.check_shards(-1, 2), 'negative shard')
X.check_shards(3, 4)
ok(True, 'shard 3 of 4 accepted')


# readings on complete rows
def rows_with(per_seed):
    out = []
    for pe in (0, 1):
        for i, sd in enumerate(Q.SEEDS):
            out.append(make_row('F', pe, sd, spec=per_seed[i]))
        for sd in Q.SEEDS:
            out.append(make_row('M', pe, sd))
    return out


def w(d, extra):
    e = dict(d)
    e.update(extra)
    return e


ALL = {('cen',): .02, ('rev',): 1, ('top1',): 1, ('dz',): .02, ('flip',): 1, ('dm',): -.01}
Rd = X.readings(rows_with([ALL] * 5))
V = Rd['pe0']['verdicts']
ok(all(V[x]['label'] == 'shown' for x in ('R_G1', 'R_G2', 'N_G1', 'N_G2', 'N_G2r')) and V['PRIMARY']['label'] == 'shown', f'all shown {V["PRIMARY"]}')
ok(V['claim'].startswith('R and N: G1 and G2 shown') and 'relative-score component' in V['claim'], f'claim {V["claim"]}')
ok(Rd['M_gates'] == dict(n=10, later_all_zero=True), 'M gates')
ok(V['Hn_G1']['label'] == 'shown' and V['Hn_G2']['label'] == 'shown' and V['claim_Hn'].startswith('Hn G1 shown'), 'natural heads evaluated, Hn sentence')
p0 = Rd['pe0']['per_seed'][0]
ok(p0['uniq_flip_beats']['N'] == 1 and p0['nat_beats'] == dict(any=NS, chg=NS) and p0['nat_chg_rows'] == p0['nat_rows'], f'unique flip beats / natural beats {p0["nat_beats"]}')
ok(p0['subset']['angI_mean'] == 5. and p0['subset']['row_chg_frac']['R'] == 1. and p0['subset']['chJ_chg_frac'] == 1., f'subset report {p0["subset"]}')
ok(abs(p0['dz_ratio']['N/R']['ratio'] - 1.) < 1e-12, 'dz_rel ratio')
ok(V['N_G4']['label'] == 'mixed' and V['N_G4']['n_zero'] == 5, 'G4 equal margins -> mixed (zeros in neither direction)')
# N fails G2 in one seed -> PRIMARY not shown; R-only claim
Rd = X.readings(rows_with([ALL] * 4 + [w(ALL, {('dz', 'N'): .005})]))
V = Rd['pe0']['verdicts']
ok(V['N_G2']['label'] == 'mixed' and V['PRIMARY']['label'] == 'not shown' and V['claim'].startswith('R G1 and G2 shown, N not both'), f'R only {V["claim"]}')
# R G1 only (no flips anywhere for R)
Rd = X.readings(rows_with([w(ALL, {('flip', 'R'): 0, ('flip', 'N'): 0})] * 5))
V = Rd['pe0']['verdicts']
ok(V['R_G2']['label'] == 'not shown' and V['claim'].startswith('R G1 only'), f'R G1 only {V["claim"]}')
# R fails, N passes -> no registered sentence (case not in AW2 5.6)
Rd = X.readings(rows_with([w(ALL, {('rev', 'R'): 0, ('flip', 'R'): 0})] * 5))
ok(Rd['pe0']['verdicts']['claim'].startswith('N G1 and G2 shown, R not both'), f'N only {Rd["pe0"]["verdicts"]["claim"]}')
# both fail -> not established
Rd = X.readings(rows_with([w(ALL, {('rev', 'R'): 0, ('flip', 'R'): 0, ('rev', 'N'): 0, ('flip', 'N'): 0})] * 5))
ok(Rd['pe0']['verdicts']['claim'].startswith('R / N not shown') and Rd['pe0']['verdicts']['PRIMARY']['label'] == 'not shown', 'no claim')
# the primary uses R and N only: raw / nc / C failing changes nothing
Rd = X.readings(rows_with([w(ALL, {('rev', 'raw'): 0, ('dz', 'nc'): 0., ('flip', 'C'): 0, ('cen', 'C'): 0.})] * 5))
ok(Rd['pe0']['verdicts']['PRIMARY']['label'] == 'shown', 'primary reads R and N only')
# G3: R vs rIR and N vs rI (3 draws pooled)
Rd = X.readings(rows_with([w(ALL, {('rev', 'N'): 3, ('rev', 'R'): 0, ('flip', 'R'): 1})] * 5))
V = Rd['pe0']['verdicts']
ok(V['N_G3']['label'].startswith('more') and V['N_G3']['n_pos'] == 5 and V['R_G3']['label'].startswith('fewer'), f'G3 {V["N_G3"]} {V["R_G3"]}')
ok(X.readings(rows_with([ALL] * 5))['pe0']['verdicts']['N_G3']['label'] == 'no consistent difference', 'G3 equal rates')
# G4 (Codex BA P2-2): sign rule unchanged, label = higher / lower than the reference; the seed mean may disagree with the 4 / 5 direction
Rd = X.readings(rows_with([w(ALL, {('dm', 'N'): -.012})] * 4 + [w(ALL, {('dm', 'N'): .49})]))
V4 = Rd['pe0']['verdicts']['N_G4']
ok(V4['label'] == X.G4_LOW and V4['n_neg'] == 4 and V4['mean'] > 0 and V4['seed_mean_sign_differs'], f'G4 lower, seed mean positive {V4}')
Rd = X.readings(rows_with([w(ALL, {('dm', 'R'): -.008})] * 4 + [ALL]))
V4 = Rd['pe0']['verdicts']['R_G4']
ok(V4['label'] == X.G4_HIGH and V4['n_pos'] == 4 and not V4['seed_mean_sign_differs'], f'G4 higher {V4}')
# the audit's example: R raises the margin by +0.02 and rIR by +0.01 -> 'higher than the reference', both raise it vs the original
spec = w(ALL, {('dm', 'R'): .02, **{('dm', c): .01 for c in X.RIR}})
Rd = X.readings(rows_with([spec] * 5))
V4 = Rd['pe0']['verdicts']['R_G4']
ok(V4['label'] == X.G4_HIGH and all(x > 0 for x in V4['cond_dmargin']) and all(x > 0 for x in V4['ref_dmargin']) and 'lowers' not in V4['label'],
   f'G4 audit example {V4}')
# natural rows: below 1 % -> insufficient, no Hn sentence; 1 row per position (3 %) is enough (no 1,000-row floor any more)
Rd = X.readings(rows_with([w(ALL, {('nat',): 0, ('nJ',): NS * 8})] * 5))
V = Rd['pe0']['verdicts']
ok(V['Hn_G1']['label'] == 'insufficient natural same-spike head rows' and V['claim_Hn'].startswith('natural same-spike head rows below'), 'natural rows insufficient')
ok(Rd['pe0']['per_seed'][0]['nat_frac'] == 0. and not Rd['pe0']['per_seed'][0]['nat_ok'], 'natural fraction reported')
Rd = X.readings(rows_with([w(ALL, {('nat',): 1, ('nJ',): NS * 8 - 1})] * 5))
p0 = Rd['pe0']['per_seed'][0]
ok(p0['nat_ok'] and p0['nat_rows'] < 1000 and Rd['pe0']['verdicts']['Hn_G1']['label'] == 'shown', f'1 % criterion only ({p0["nat_rows"]} rows)')
Rd = X.readings(rows_with([w(ALL, {('cen', 'Hn'): 0.})] * 5))
ok(Rd['pe0']['verdicts']['Hn_G1']['label'] == 'not shown' and Rd['pe0']['verdicts']['claim_Hn'] == 'Hn G1 not shown -> no Hn sentence', 'Hn sentence needs Hn G1')
# registered ratio with a zero denominator -> NA
Rd = X.readings(rows_with([w(ALL, {('dz', 'R'): 0.})] * 5))
ok(Rd['pe0']['per_seed'][0]['dz_ratio']['N/R']['ratio'] == 'NA' and Rd['pe0']['per_seed'][0]['dz_ratio']['R/raw']['ratio'] == 0., 'ratio NA on a zero denominator')
# near threshold, both ends included
for v, want in ((.009, True), (.011, True), (.0089, False)):
    Rd = X.readings(rows_with([w(ALL, {('cen',): v, ('dz',): v})] * 5))
    fl = Rd['pe0']['per_seed'][0]['near_threshold']
    ok(('N G1 cen' in fl and 'R G2 dz_rel' in fl and 'N_rel G2r dz_rel' in fl) == want, f'near threshold at {v}: {fl}')
# flip co-occurrence counts by hand: full {0, 1}, rel {1, 2}, com {1, 3} on each of 7 sources
spec = w(ALL, {('flip', 'N'): 2, ('flips', 'N'): [0, 1], ('flip', 'N_rel'): 2, ('flips', 'N_rel'): [1, 2], ('flip', 'N_com'): 2, ('flips', 'N_com'): [1, 3]})
Rd = X.readings(rows_with([spec] * 5))
vn = Rd['pe0']['per_seed'][0]['venn_N']
ok(vn['full'] == 14 and vn['full&rel&com'] == 7 and vn['full_only'] == 7 and vn['rel_only'] == 7 and vn['com_only'] == 7 and vn['rel&com'] == 7
   and vn['uniq_full'] == 2 and vn['uniq_rel'] == 2, f'venn {vn}')
ok(Rd['pe0']['per_seed'][0]['uniq_flip_beats']['N_com'] == 2, 'unique flip beats per condition')
# lag table and a missing seed
Rd = X.readings(rows_with([ALL] * 5))
ok([Rd['pe0']['lags_report'][str(lag)][0]['N']['n_src'] for lag in range(1, 10)] == [7, 7, 7, 6, 5, 4, 3, 2, 1], 'sources per lag')
ok(Rd['pe0']['lags_report']['1'][0]['mask']['noorth'] == [0, 0, 0] and Rd['pe0']['lags_report']['1'][0]['mask']['qchg']['R'] == 7 * 32, 'lag mask totals add lists / dicts')
stops(lambda: X.readings(rows_with([ALL] * 5)[1:]), 'a missing seed')

# ------------------------------------------------------------------------------------------------------------------ fix1
# 13. the post-write path at the registered size (n = 4,096 beats -> 28,672 observations per family) makes no BLAS call. The registered
# run died with a segfault in numpy's MKL cblas_dsyrk (np.corrcoef -> np.cov -> dot) right after writing the first npz; it did not
# reproduce in a fresh process, so the guard bans the BLAS-backed numpy entry points instead of waiting for a crash.
import ast  # noqa: E402
import inspect  # noqa: E402
import re  # noqa: E402
import numpy.lib.function_base as NFB  # noqa: E402


class NoBLAS:
    """numpy's BLAS-backed entry points raise inside the block (np.cov's internal dot included)"""
    NP = ('dot', 'vdot', 'inner', 'matmul', 'tensordot', 'einsum', 'cov', 'corrcoef')
    LA = ('norm', 'solve', 'inv', 'lstsq', 'svd', 'eigh', 'qr', 'det', 'multi_dot')

    @staticmethod
    def ban(name):
        def f(*a, **k):
            raise RuntimeError(f'BLAS-backed numpy {name} called')
        return f

    def __enter__(self):
        self.saved = [(np, x, getattr(np, x)) for x in self.NP] + [(np.linalg, x, getattr(np.linalg, x)) for x in self.LA] + [(NFB, 'dot', NFB.dot)]
        for mod, x, _ in self.saved:
            setattr(mod, x, self.ban(x))
        return self

    def __exit__(self, *e):
        for mod, x, v in self.saved:
            setattr(mod, x, v)


def blas_raises(f):
    try:
        f()
    except RuntimeError as e:
        return 'BLAS-backed' in str(e)
    return False


_cov = np.cov
rng = np.random.default_rng(23)
a_, b_ = rng.normal(size=28672), rng.normal(size=28672)
with NoBLAS():
    ok(blas_raises(lambda: np.corrcoef(a_, b_)) and blas_raises(lambda: _cov(a_, b_)) and blas_raises(lambda: np.dot(a_, b_)),
       'the guard catches np.corrcoef, the dot inside np.cov and np.dot')
ok(np.corrcoef(a_, b_).shape == (2, 2), 'the guard is removed after the block')
# the code of the post-write functions (docstrings, comments and decorators left out) names no BLAS entry point and no @ product
POST = (X.npz_read, X.nested, X.joint_summary, X.spearman, X.pearson_sums, X.rank_avg, X.additivity, X.check_row, X.check_derived,
        X.check_mask, X.check_npz, X.repro_diff, X.qa19_view)
pat = re.compile(r'\b(dot|vdot|inner|matmul|tensordot|einsum|cov|corrcoef|linalg|multi_dot)\b|@')
for fn in POST:
    tree = ast.parse(inspect.getsource(fn).lstrip())
    fd = tree.body[0]
    fd.decorator_list = []
    if fd.body and isinstance(fd.body[0], ast.Expr) and isinstance(getattr(fd.body[0], 'value', None), ast.Constant):
        fd.body = fd.body[1:] or [ast.Pass()]
    code = ast.unparse(fd)
    ok(not pat.search(code), f'{fn.__name__}: no BLAS call in the code ({pat.search(code)})')
# pearson_sums = np.corrcoef (computed outside the guard) and spearman = scipy at the registered size, with ties
ok(abs(X.pearson_sums(a_, b_) - np.corrcoef(a_, b_)[0, 1]) < 1e-12, 'pearson_sums = np.corrcoef (28,672 observations)')
ok(X.pearson_sums(a_, a_) == 1. and X.pearson_sums(a_, -a_) == -1., 'pearson_sums clipped to [-1, 1]')
t_ = np.round(a_ * 3)                                   # many ties
b2 = np.where(rng.random(28672) < .3, 0., b_ + a_)
try:
    from scipy.stats import spearmanr
    with NoBLAS():
        sp_ = X.spearman(t_, b2)
    ok(abs(sp_['rho'] - spearmanr(t_, b2)[0]) < 1e-12 and sp_['n'] == 28672, f'spearman = scipy at the registered size with ties {sp_}')
except ImportError:
    ok(True, 'scipy missing')
# the whole post-write path of one F key at n = 4,096 (consistent fake row and arrays): write -> re-read -> joint summary -> row and
# npz checks, all under the guard; the re-read arrays equal the written ones (names, dtypes, values)
NF = 4096
RFF = make_row('F', 0, 42, n=NF)
AFF = make_arrays(RFF)
ok(len(AFF) == 995 and sorted({v.shape for v in AFF.values()}) == [(NF,)] and {str(v.dtype) for v in AFF.values()} == {'int8', 'int64', 'float64'},
   'full-size fake arrays: 995 x 4,096, int8 / int64 / float64')
ok(all(RFF['joint'][fk]['n_obs'] == 7 * NF for fk in X.FKS), 'joint summary over 28,672 observations per family')
tmpf = tempfile.mkdtemp(prefix='x0m_fix1_')
try:
    pf = os.path.join(tmpf, 'F0_seed42.npz')
    np.savez_compressed(pf, **AFF)
    with NoBLAS():
        back = X.npz_read(pf)
        ok(set(back) == set(AFF) and all(back[x].dtype == AFF[x].dtype and np.array_equal(back[x], AFF[x]) for x in AFF), 'npz re-read = written')
        ok(X.repro_diff(RFF['joint'], X.joint_summary(X.nested(back))) == [], 'joint summary from the re-read file = the row')
        CE_ = Q.CE
        CE_.walk_finite(RFF)
        X.check_row(RFF, KF, NF, REG)
        X.check_npz(RFF, back, NF)
        ok(True, 'check_row and check_npz pass at n = 4,096 without a BLAS call')
        r_ = copy.deepcopy(RFF)
        r_['joint']['bump1']['spearman']['N_cen_absdm'].update(n=1)
        stops(lambda: X.check_npz(r_, back, NF), 'full size: joint summary != recomputed still stops')
    json.dumps(RFF)
    ok(True, 'the full-size row serialises')
finally:
    shutil.rmtree(tmpf)

# 14. fix1 provenance: the code runs at the correction tag, and the pre-registration tag differs from it only in the fixed files
ok(X.REG_TAG == 'exp/nsmt-flif-neo-20261223-qa24-prereg' and X.FIX_TAG == 'exp/nsmt-flif-neo-20261223-qa24-fix1', 'tag names')
FX = sorted(X.FIX_FILES)
ok(len(FX) == 4 and all(x.startswith('NSMT/nsmt_flif_v1/classification/') for x in FX), 'four fixed files, repository-root paths')
ok(X.fix_diff_bad(FX) == [] and X.fix_diff_bad(FX + ['docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md']) == [],
   'fixed files (+ the two text records) -> OK')
ok(X.fix_diff_bad(FX + ['NSMT/nsmt_flif_v1/classification/qint_eval.py']) == ['NSMT/nsmt_flif_v1/classification/qint_eval.py'], 'another code file')
ok(X.fix_diff_bad(FX + ['NSMT/nsmt_flif_v1/classification/results/x.json']) != [], 'a results file')
ok(X.fix_diff_bad(FX[1:]) == [FX[0]], 'a fixed file that did not change')
ok(X.fix_diff_bad([x.replace('NSMT/', '', 1) for x in FX]) != [], 'folder-relative paths are not the fixed files')


def fake_git(reg='p00000001', fix='f00000001', diff='\n'.join(FX + ['docs/MODI_PROJECT_LOG.md']), status=''):
    def g(*a):
        if a[:2] == ('rev-parse', '--short=9'):
            return {f'{X.REG_TAG}^{{commit}}': reg, f'{X.FIX_TAG}^{{commit}}': fix}.get(a[2])
        if a[0] == 'diff':
            ok(list(a[1:3]) == ['--name-only', '--no-renames'] and not any(x == '--' for x in a), f'diff without a pathspec {a}')
            return diff
        if a[0] == 'status':
            return status
        return None
    return g


def with_git(g, sha, f):
    old_g, old_s = Q.git, Q.C.EVAL_SHA
    Q.git, Q.C.EVAL_SHA = g, sha
    try:
        return f()
    finally:
        Q.git, Q.C.EVAL_SHA = old_g, old_s


ok(with_git(fake_git(), 'f00000001', X.require_registered) == 'f00000001', 'correction tag, allowed diff -> runs (returns the fix commit)')
stops(lambda: with_git(fake_git(), 'p00000001', X.require_registered), 'running at the pre-registration commit')
stops(lambda: with_git(fake_git(fix=None), 'f00000001', X.require_registered), 'correction tag missing')
stops(lambda: with_git(fake_git(reg=None), 'f00000001', X.require_registered), 'pre-registration tag missing')
stops(lambda: with_git(fake_git(diff='\n'.join(FX + ['NSMT/nsmt_flif_v1/classification/qint_eval.py'])), 'f00000001', X.require_registered),
      'another code file changed')
stops(lambda: with_git(fake_git(diff='\n'.join(FX[:3])), 'f00000001', X.require_registered), 'a fixed file missing from the diff')
stops(lambda: with_git(fake_git(diff=None), 'f00000001', X.require_registered), 'git diff fails')
stops(lambda: with_git(fake_git(status=' M NSMT/nsmt_flif_v1/classification/qint_eval_x0m.py'), 'f00000001', X.require_registered), 'dirty code')
stops(lambda: with_git(fake_git(status=None), 'f00000001', X.require_registered), 'git status fails')

print(f'ALL PASS ({NPASS} checks)')
