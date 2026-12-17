"""MODI 2026-12-17 (qa19, revised after Codex AF): tests of qint_eval's score metrics, query transforms, row checks and reading rules on
hand-made tensors / rows (CPU). Expected values are written here by hand, not taken from the judge's constants (the fixture uses the
module's condition names only to build complete rows). usage: python -I -B test_qint_eval.py"""
import copy
import json
import math
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qint_eval as Q  # noqa: E402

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


def blk(q, qc, K, B, V=None, gamma=1.0):
    """one beat, one head, one step: q, qc [dh]; K [N, dh]; B [N]."""
    q, qc, K, B = t64(q), t64(qc), t64(K), t64(B)
    V = K if V is None else t64(V)
    return Q.score_block(q[None, None], qc[None, None], K[None, None, None], V[None, None, None], B[None], gamma)


K3 = [[1., 0.], [0., 1.], [1., 1.]]

# 1. hand example: a same-size rotation reverses exactly one of three pairs, keeps the top key, centred change 1.0
r = blk([1., .5], [.5, 1.], K3, [0., 0., 0.])
ok(r['pairs'] == 3 and r['rev'] == 1 and r['newtie'] == 0 and r['rev_robust'] == 1, f'hand example reversals {r}')
ok(r['top1_n'] == 1 and r['top1_ch'] == 0, f'hand example top-1 {r}')
ok(abs(r['cen_sum'] - 1.0) < 1e-12 and r['cen_n'] == 1, f'hand example centred change {r}')
# centred rows: c = (0, -.5, .5), c' = (-.5, 0, .5): cos = .25 / .5 = .5 -> 60 degrees
ok(abs(r['cang_sum'] - 60.) < 1e-9 and r['cang_n'] == 1, f'hand example centred-row angle {r}')

# 2. Codex AE P1-4 example (bias 0, Q1 = 2 Q2): scaling changes no ranking but the centred scores (raw); norm control removes it all
q = [1., .5]
r = blk(q, [2., 1.], K3, [0., 0., 0.])
ok(r['rev'] == 0 and r['top1_ch'] == 0 and abs(r['cen_sum'] - 1.0) < 1e-12, f'scaled query without bias {r}')
qn = Q.norm_control(t64(q)[None, None], t64([2., 1.])[None, None])
ok(torch.equal(qn, t64(q)[None, None]), f'norm control of 2q is q exactly: {qn}')
r = blk(q, qn[0, 0].tolist(), K3, [0., 0., 0.])
ok(r['rev'] == 0 and r['cen_sum'] == 0.0 and r['zrel_sum'] == 0.0 and r['cang_sum'] == 0.0, f'norm-controlled scaled query: no change {r}')

# 3. with a bias, size alone reverses a pair and the top key (why the primary condition is norm-controlled) ...
r = blk([1.], [2.], [[1.], [0.]], [0., 1.5])
ok(r['pairs'] == 1 and r['rev'] == 1 and r['top1_n'] == 1 and r['top1_ch'] == 1, f'bias + size reversal {r}')
# ... and the norm-controlled version of a pure positive scaling removes it (Codex AF P2-6, row 2)
qn = Q.norm_control(t64([1.])[None, None], t64([2.])[None, None])[0, 0].tolist()
r = blk([1.], qn, [[1.], [0.]], [0., 1.5])
ok(r['rev'] == 0 and r['top1_ch'] == 0 and r['newtie'] == 0, f'bias + nc of a scaled query: no change {r}')

# 4. ties: identical keys are excluded from the pairs; a pair that becomes tied is a new tie, not a reversal, and the unique top is lost
r = blk([1., .5], [.5, 1.], [[1., 0.], [1., 0.], [0., 1.]], [0., 0., 0.])
ok(r['pairs'] == 2, f'tied identical keys excluded {r}')
r = blk([1., 0.], [1. / math.sqrt(2), 1. / math.sqrt(2)], [[1., 0.], [0., 1.]], [0., 0.])
ok(r['pairs'] == 1 and r['rev'] == 0 and r['newtie'] == 1 and r['top1_n'] == 1 and r['top1_ch'] == 1, f'new tie {r}')
r = blk([1., .5], [.5, 1.], [[1., 0.], [1., 0.]], [0., 0.])
ok(r['cen_n'] == 0 and r['pairs'] == 0 and r['top1_n'] == 0 and r['cang_n'] == 0, f'all keys identical {r}')

# 5. Codex AF P1-3: the score difference changes, the order does not -> centred change > 0, no reversal, no top-1 change
r = blk([1., 0.], [.8, .6], [[1., 0.], [0., 1.]], [0., 0.])
ok(r['rev'] == 0 and r['top1_ch'] == 0 and r['cen_sum'] > 0.5, f'difference changes, order kept {r}')

# 6. Codex AF P2-1: same-size query, the content score only halves but the biased score reverses; nc_content (no bias) does not
qa, qb = [1., 0.], [.5, math.sqrt(3) / 2]
rb = blk(qa, qb, [[1., 0.], [0., 0.]], [0., .75])
rc = blk(qa, qb, [[1., 0.], [0., 0.]], [0., 0.])
ok(rb['rev'] == 1 and rc['rev'] == 0, f'bias-included vs content-only reversal {rb} {rc}')

# 7. Codex AF P1-1: identical non-unit vectors -> query and Z angles exactly 0 (acos would give about 1.2e-6 degrees)
qv = t64([[[1., 1., 0., 0.]]])
qb_ = Q.query_block(qv, qv.clone())
ok(qb_['ang_sum'] == 0.0 and qb_['nrel_sum'] == 0.0 and qb_['nrel_max'] == 0.0, f'identical query angle {qb_}')
r = blk([1., 1., 0., 0.], [1., 1., 0., 0.], [[1., 0., 0., 0.], [0., 1., 1., 0.], [1., 1., 0., 1.]], [0., .1, .2])
ok(r['zang_sum'] == 0.0 and r['cang_sum'] == 0.0 and r['zrel_sum'] == 0.0, f'identical query, Z angle {r}')
g = torch.Generator().manual_seed(11)
big = torch.randn(4096, 8, 48, generator=g, dtype=torch.float64)
ok(Q.query_block(big, big.clone())['ang_sum'] == 0.0, 'many identical random queries: angle sum exactly 0')
ok(float(Q.angle_deg(t64([1., 0.]), t64([0., 3.]))) == 90.0 or abs(float(Q.angle_deg(t64([1., 0.]), t64([0., 3.]))) - 90.) < 1e-12, 'right angle')
qb_ = Q.query_block(t64([[[1., 0.]]]), t64([[[0., 2.]]]))
ok(abs(qb_['ang_sum'] - 90.) < 1e-9 and abs(qb_['nrel_sum'] - 1.) < 1e-12 and qb_['zero'] == 0 and qb_['n'] == 1, f'query block {qb_}')
qb_ = Q.query_block(t64([[[0., 0.]]]), t64([[[0., 2.]]]))
ok(qb_['zero'] == 1 and qb_['ang_n'] == 0, f'zero-norm query counted {qb_}')

# 8. matched-angle rotation keeps size and angle, is reproducible per draw, and returns q exactly when nothing changed
g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
qa = t64([[[1., 2., 3., 4.]]])
qb2 = t64([[[1.5, 2., 2., 4.5]]])
ra, rb_ = Q.rotate(qa, qb2, g1), Q.rotate(qa, qb2, g2)
ang = lambda x, y: math.degrees(math.acos(float((x * y).sum() / (x.norm() * y.norm()))))
ok(torch.equal(ra, rb_), 'rotation reproducible with the same generator')
ok(abs(float(ra.norm()) - float(qa.norm())) < 1e-12 and abs(ang(ra, qa) - ang(qb2, qa)) < 1e-6, 'rotation keeps size and angle')
ok(torch.equal(Q.rotate(qa, qa.clone(), torch.Generator().manual_seed(0)), qa), 'rotation of an unchanged query is q exactly')
ok(not torch.equal(Q.gen_for(('F', 0, 42), 'bump0.3', 1, 0).initial_seed() * torch.ones(1),
                   Q.gen_for(('F', 0, 42), 'bump0.3', 1, 1).initial_seed() * torch.ones(1)), 'draws use different generators')
stops(lambda: Q.norm_control(t64([[[0., 0.]]]), t64([[[1., 0.]]])), 'zero-norm query')

# 9. Codex AF P1-6: the float32 value (upcast) is what the score metrics see; an f32 round trip is idempotent
x = t64([[[1. / 3., 2. / 3.]]])
ok(torch.equal(Q.f32(Q.f32(x)), Q.f32(x)) and not torch.equal(Q.f32(x), x), 'float32 rounding used for the metrics')

# 10. Codex AF P1-2: the two parts of Z' - Z add up; identical values -> the relative part is exactly 0 even with reversed ranks
qq, qc = t64([[[1., .5]]]), t64([[[.5, 1.]]])
Kx = t64(K3)[None, None, None]
Bz = t64([[0., .2, .1]])
zr, zc = Q.decomp(qq, qc, Kx, Kx, Bz, 1.0)
s1 = (qq[0, 0] @ t64(K3).T) + Bz[0]
s2 = (qc[0, 0] @ t64(K3).T) + Bz[0]
ok(torch.allclose((zr + zc)[0, 0, 0], (s2 - s1) @ t64(K3), atol=1e-12), 'relative + common part = Z change')
Vsame = t64([[1., 1.], [1., 1.], [1., 1.]])[None, None, None]
qc2 = t64([[[1., 1.]]])            # scores (1, .7, 1.6) -> (1, 1.2, 2.1): keys 0 / 1 reverse, the row mean moves by 1 / 3
ok(blk([1., .5], [1., 1.], K3, [0., .2, .1])['rev'] == 1, 'the example reverses a pair')
zr, zc = Q.decomp(qq, qc2, Kx, Vsame, Bz, 1.0)
ok(float(zr.abs().max()) < 1e-12 and float(zc.abs().max()) > 0, 'identical values: relative part 0, common part carries the change')

# ------------------------------------------------------------------------------------------- complete rows (check_row, load, readings)
REG = 'abc123def'
HEX = 'ab' * 32


def sblock(rows, cen=0., rev=0, top1=0, zero=False):
    if zero:
        return dict(rows=rows, cen_sum=0., cen_n=rows, cang_sum=0., cang_n=rows, pairs=10 * rows, rev=0, rev_robust=0, newtie=0, top1_n=rows,
                    top1_ch=0, zang_sum=0., zang_n=rows, zrel_sum=0., zrel_n=rows)
    return dict(rows=rows, cen_sum=cen * rows, cen_n=rows, cang_sum=2. * rows, cang_n=rows, pairs=10 * rows, rev=rev, rev_robust=rev, newtie=0,
                top1_n=rows, top1_ch=top1, zang_sum=1. * rows, zang_n=rows, zrel_sum=.1 * rows, zrel_n=rows)


def qblock(nq, sized, zero=False):
    if zero:
        return dict(n=nq, ang_sum=0., ang_n=nq, nrel_sum=0., nrel_max=0., zero=0)
    return dict(n=nq, ang_sum=1. * nq, ang_n=nq, nrel_sum=1e-9 * nq if sized else .1 * nq, nrel_max=1e-8 if sized else .2, zero=0)


def prow(n, dz=0., nflip=0, dm=0., zero=False):
    if zero:
        return dict(dz=0., dz_rel=0., flip=0., n_flip=0, n_flip_notie=0, n=n, dmargin=0., dmargin_se=0., dce=0., df1=0.)
    return dict(dz=dz * 3, dz_rel=dz, flip=nflip / n, n_flip=nflip, n_flip_notie=nflip, n=n, dmargin=dm, dmargin_se=.001, dce=.001, df1=0.)


def make_row(mdl, pe, seed, n=4096, spec=None):
    """a complete valid row; spec[(name, fk, cond)] / spec[(name, cond)] / spec[(name,)] overrides the F values
    (names: cen rev top1 dz flip dm pair)."""
    spec = spec or {}

    def g(name, fk, c, d):
        for kk in ((name, fk, c), (name, c), (name,)):
            if kk in spec:
                return spec[kk]
        return d
    M = mdl == 'M'
    rows_s, nq = 4 * n * 8, n * 8
    suite, sha = Q.PARTS[(mdl, pe, Q.part_of(seed))]
    fam, pair = {}, {}
    for fk in ('bump0.3', 'bump1'):
        src = {}
        for k in Q.SRC:
            pos = {}
            for t in range(k + 1, Q.NTOK):
                pos[str(t)] = dict(lag=t - k, q={c: qblock(nq, c != 'raw', zero=M and c != 'other') for c in Q.QCOND},
                                   s={c: sblock(rows_s, g('cen', fk, c, .02), g('rev', fk, c, 1), g('top1', fk, c, 1), zero=M and c != 'other')
                                      for c in Q.QCOND})
            P = {c: prow(n, g('dz', fk, c, .02), g('flip', fk, c, 1), g('dm', fk, c, -.01), zero=M) for c in Q.PCOND}
            src[str(k)] = dict(S=[k - 1, k], r=k, tok_change=.5, pos=pos, P=P,
                               pair=dict(mean=0., se=0.) if M else dict(mean=g('pair', fk, 'nc', -.001), se=.0005))
        fam[fk] = src
        pair[fk] = dict(mean=0., se=0.) if M else dict(mean=g('pair', fk, 'nc', -.001), se=.0005)
    gates = dict(base_metric_dev=0., given=0., sham_tok=0., sham_z=0., z_recon_maxabs=1e-6, z_max=1., decomp_maxabs=1e-6, nc_norm_relerr_max=1e-8,
                 rand_norm_relerr_max=1e-8, rand_ang_err_max_deg=1e-6, state_same=0., n_test_all=32833, n_fit=8192)
    return dict(key=[mdl, pe, seed], suite=suite, cond=Q.COND[mdl], ckpt_sha=sha, result_sha256=HEX, model_sha256=HEX, config_sha256=HEX,
                eval_sha=REG, backend=Q.BACKEND, n=n, sigma=.1, gates=gates, base=dict(q_norm=[1.] * 11), fam=fam, pair=pair, time_s=1.)


NS = 4
RF, RM = make_row('F', 0, 42, n=NS), make_row('M', 1, 7, n=NS)
Q.check_row(RF, ('F', 0, 42), NS, REG)
Q.check_row(RM, ('M', 1, 7), NS, REG)
ok(True, 'valid F and M rows pass')
ok(Q.m_zero(RM) and not Q.m_zero(RF), 'M zero detector')


def mut(base, key, f, why):
    r = copy.deepcopy(base)
    f(r)
    stops(lambda: Q.check_row(r, key, NS, REG), why)


KF, KM = ('F', 0, 42), ('M', 1, 7)
S0 = lambda r: r['fam']['bump0.3']['1']['pos']['2']['s']['nc']
Q0 = lambda r: r['fam']['bump0.3']['1']['pos']['2']['q']['nc']
P0 = lambda r: r['fam']['bump0.3']['1']['P']['nc']
mut(RF, KF, lambda r: r.update(eval_sha='stale'), 'stale eval sha')
mut(RF, KF, lambda r: r.update(base={}), 'empty base')
mut(RF, KF, lambda r: r['base']['q_norm'].pop(), 'base q_norm length')
mut(RF, KF, lambda r: r.update(model_sha256='garbage'), 'garbage model hash')
mut(RF, KF, lambda r: r.update(config_sha256=HEX.upper()), 'non-lowercase config hash')
mut(RF, KF, lambda r: r['gates'].update(z_recon_maxabs=1e6), 'Z reconstruction tolerance')
mut(RF, KF, lambda r: r['gates'].update(decomp_maxabs=1e6), 'decomposition tolerance')
mut(RF, KF, lambda r: r['gates'].update(rand_ang_err_max_deg=.1), 'rand angle tolerance')
mut(RF, KF, lambda r: r['gates'].update(n_fit=8191), 'fit sample size')
mut(RF, KF, lambda r: r['gates'].pop('sham_z'), 'missing gate')
mut(RF, KF, lambda r: S0(r).update(pairs=0, rev=1), 'reversals > pairs')
mut(RF, KF, lambda r: S0(r).update(top1_n=0, top1_ch=1), 'top-1 changes > rows with a unique top')
mut(RF, KF, lambda r: S0(r).update(rev_robust=S0(r)['rev'] + 1), 'robust reversals > reversals')
mut(RF, KF, lambda r: S0(r).update(rev=True), 'bool count')
mut(RF, KF, lambda r: S0(r).update(cen_sum='0.1'), 'string number')
mut(RF, KF, lambda r: S0(r).update(cang_sum=181. * S0(r)['cang_n']), 'angle sum > 180 per row')
mut(RF, KF, lambda r: S0(r).pop('cen_n'), 'missing score key')
mut(RF, KF, lambda r: S0(r).update(rows=S0(r)['rows'] - 1), 'score rows')
mut(RF, KF, lambda r: Q0(r).update(nrel_max=.1), 'nc size not restored')
mut(RF, KF, lambda r: Q0(r).update(zero=1), 'zero-norm query rows')
mut(RF, KF, lambda r: P0(r).update(n_flip=1, flip=0.), 'flip share != n_flip / n')
mut(RF, KF, lambda r: P0(r).update(n_flip_notie=P0(r)['n_flip'] + 1), 'no-tie flips > flips')
mut(RF, KF, lambda r: P0(r).update(n=NS + 1), 'prediction n')
mut(RF, KF, lambda r: P0(r).update(dmargin_se=-1.), 'negative SE')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1'].update(tok_change=0.), 'no token change')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['pos'].pop('5'), 'missing later position')
mut(RF, KF, lambda r: r['fam']['bump0.3']['1']['P'].pop('nc_rel'), 'missing prediction condition')
mut(RF, KF, lambda r: r['pair'].pop('bump1'), 'missing family pair')
mut(RF, KF, lambda r: r.update(suite='flif-v1-mitbih-ctl'), 'wrong suite')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['P']['nc'].update(dmargin=1.), 'M margin change')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['P']['nc_com'].update(dz=.1, dz_rel=.1), 'M common-part change')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['pos']['9']['s']['rand2'].update(zang_sum=5.), 'M Z angle')
mut(RM, KM, lambda r: r['fam']['bump1']['3']['pos']['9']['q']['nc_content'].update(ang_sum=1e-9), 'M query angle')
mut(RM, KM, lambda r: r['pair']['bump0.3'].update(mean=1e-9), 'M paired margin')
r_ok = copy.deepcopy(RM)
r_ok['fam']['bump1']['3']['pos']['9']['s']['other'].update(cen_sum=1., cang_sum=1., rev=1, rev_robust=1, zang_sum=1., zrel_sum=1.)
Q.check_row(r_ok, KM, NS, REG)
ok(True, "M changes under 'other' are allowed")

# load(): strict JSON (nested duplicate key), all 20 keys once
tmp = tempfile.mkdtemp(prefix='qint_test_')
try:
    full = [make_row(*k) for k in Q.KEYS]
    with open(os.path.join(tmp, 'rows-shard0of1.jsonl'), 'w') as fh:
        for r in full:
            fh.write(json.dumps(r) + '\n')
    got = Q.load(tmp, verify=False)
    ok([tuple(r['key']) for r in got] == list(Q.KEYS), 'load: 20 rows in the fixed order')
    with open(os.path.join(tmp, 'rows-shard0of1.jsonl'), 'w') as fh:
        for r in full[:-1]:
            fh.write(json.dumps(r) + '\n')
    stops(lambda: Q.load(tmp, verify=False), 'load: a missing row')
    with open(os.path.join(tmp, 'rows-shard0of1.jsonl'), 'w') as fh:
        for r in full + full[:1]:
            fh.write(json.dumps(r) + '\n')
    stops(lambda: Q.load(tmp, verify=False), 'load: a duplicated row')
    with open(os.path.join(tmp, 'rows-shard0of1.jsonl'), 'w') as fh:
        for i, r in enumerate(full):
            ln = json.dumps(r)
            if i == 0:
                ln = ln.replace('"rev": 1,', '"rev": 1, "rev": 1,', 1)
            fh.write(ln + '\n')
    stops(lambda: Q.load(tmp, verify=False), 'load: nested duplicate JSON key')
    with open(os.path.join(tmp, 'rows-shard0of1.jsonl'), 'w') as fh:
        for i, r in enumerate(full):
            r2 = dict(r, eval_sha='other1234') if i == 3 else r
            fh.write(json.dumps(r2) + '\n')
    stops(lambda: Q.load(tmp, verify=False), 'load: two evaluation commits')
finally:
    shutil.rmtree(tmp)


# readings on complete rows
def rows_with(per_seed, extra=None):
    """per_seed[i] = spec of the F row of seed i (both bias settings); M rows all zero"""
    out = []
    for pe in (0, 1):
        for i, sd in enumerate(Q.SEEDS):
            sp = dict(per_seed[i])
            if extra:
                sp.update(extra)
            out.append(make_row('F', pe, sd, n=NS, spec=sp))
        for sd in Q.SEEDS:
            out.append(make_row('M', pe, sd, n=NS))
    return out


def w(d, extra):
    e = dict(d)
    e.update(extra)
    return e


ALL = {('cen',): .02, ('rev',): 1, ('top1',): 1, ('dz',): .02, ('flip',): 1, ('dm',): -.01}
R = Q.readings(rows_with([ALL] * 5))
p0 = R['pe0']
ok(p0['Q1']['label'] == 'shown' and p0['Q2']['label'] == 'shown' and p0['Q2r']['label'] == 'shown' and p0['Q3']['n_neg'] == 5
   and p0['Q3']['label'].startswith('real history') and R['M_gates'] == dict(n=10, later_all_zero=True), f'all pass {p0["Q1"]} {p0["Q3"]}')
bad = {('cen',): .02, ('rev',): 1, ('top1',): 1, ('dz',): .009, ('flip',): 1, ('dm',): .01}
R = Q.readings(rows_with([ALL] * 3 + [w(bad, {('cen',): .009})] * 2))
ok(R['pe1']['Q1']['label'] == 'mixed' and R['pe1']['Q2']['label'] == 'mixed' and R['pe1']['Q3']['label'] == 'mixed', 'three of five -> mixed')
R = Q.readings(rows_with([w(ALL, {('rev',): 0, ('flip',): 0, ('dm',): .01})] * 5))
ok(R['pe0']['Q1']['label'] == 'not shown' and R['pe0']['Q2']['label'] == 'not shown' and R['pe0']['Q3']['label'].startswith('altered'),
   'no reversal / no flip / positive margins -> not shown, opposite direction')
ok(R['pe0']['Q1']['components'] == dict(cen=5, rev=0, top1=5), f'Q1 components reported separately {R["pe0"]["Q1"]["components"]}')
# Codex AF P1-4: zeros are on neither side; 4 negatives + one large positive -> 4 / 5 rule, mean reported separately
R = Q.readings(rows_with([w(ALL, {('dm',): 0.})] * 5))
ok(R['pe0']['Q3']['label'] == 'all zero' and R['pe0']['Q3']['n_zero'] == 5, f'all-zero margins {R["pe0"]["Q3"]}')
R = Q.readings(rows_with([w(ALL, {('dm',): -.01})] + [w(ALL, {('dm',): 0.})] * 4))
ok(R['pe0']['Q3']['label'] == 'mixed', f'one negative + four zeros -> mixed {R["pe0"]["Q3"]}')
R = Q.readings(rows_with([w(ALL, {('dm',): -.01})] * 4 + [w(ALL, {('dm',): 1.})]))
ok(R['pe0']['Q3']['label'].startswith('real history') and R['pe0']['Q3']['n_neg'] == 4 and R['pe0']['Q3']['mean'] > 0,
   f'four negative, one large positive {R["pe0"]["Q3"]}')
# top-1 change required for Q1
R = Q.readings(rows_with([w(ALL, {('top1',): 0})] * 4 + [ALL]))
ok(R['pe0']['Q1']['n_pass'] == 1, 'top-1 change required for Q1')
# primary family and the nc condition only: the opposite in bump1 / raw / rand / nc_rel changes nothing in Q1 / Q2 / Q3
R = Q.readings(rows_with([ALL] * 5, extra={('cen', 'bump1', 'nc'): 0., ('rev', 'bump1', 'nc'): 0, ('dz', 'bump1', 'nc'): 0., ('dm', 'bump1', 'nc'): 1.,
                                           ('cen', 'raw'): 0., ('rev', 'raw'): 0, ('dz', 'raw'): 0., ('flip', 'raw'): 0, ('dm', 'raw'): 1.,
                                           ('rev', 'rand0'): 0, ('dm', 'rand1'): 1.}))
ok(R['pe0']['Q1']['label'] == 'shown' and R['pe0']['Q2']['label'] == 'shown' and R['pe0']['Q3']['label'].startswith('real history'),
   'primary family and nc only')
R = Q.readings(rows_with([ALL] * 5, extra={('dz', 'nc_rel'): 0., ('flip', 'nc_rel'): 0}))
ok(R['pe0']['Q2']['label'] == 'shown' and R['pe0']['Q2r']['label'] == 'not shown', 'Q2r reads nc_rel only')
# Q5aux: nc reversal rate vs the three random draws pooled (zero on neither side)
R = Q.readings(rows_with([w(ALL, {('rev', 'nc'): 3, ('rev', 'rand0'): 1, ('rev', 'rand1'): 1, ('rev', 'rand2'): 1})] * 5))
ok(R['pe0']['Q5aux']['label'].startswith('more') and R['pe0']['Q5aux']['n_pos'] == 5, f'Q5aux more {R["pe0"]["Q5aux"]}')
R = Q.readings(rows_with([ALL] * 5))
ok(R['pe0']['Q5aux']['label'] == 'no consistent difference' and R['pe0']['Q5aux']['n_pos'] == 0, f'Q5aux equal rates {R["pe0"]["Q5aux"]}')
# Q3p: the paired nc - rand margin difference
R = Q.readings(rows_with([w(ALL, {('pair',): -.002})] * 4 + [w(ALL, {('pair',): .5})]))
ok(R['pe0']['Q3p']['label'].startswith('altered-history query lowers the margin more') and R['pe0']['Q3p']['n_neg'] == 4, f'Q3p {R["pe0"]["Q3p"]}')
# near threshold, both ends included (Codex AF P3-1): 0.009 / 0.010 / 0.011 flagged, 0.0089 / 0.0111 not
for v, want in ((.009, True), (.010, True), (.011, True), (.0089, False), (.0111, False)):
    R = Q.readings(rows_with([w(ALL, {('cen',): v, ('dz',): v})] * 5))
    fl = R['pe0']['per_seed'][0]['near_threshold']
    ok(('Q1 cen' in fl and 'Q2 dz_rel' in fl and 'Q2r dz_rel' in fl) == want and (len(fl) == 0) != want, f'near threshold at {v}: {fl}')
# lag table: sources that contribute per lag (7 at lags 1-3, then 6 ... 1)
R = Q.readings(rows_with([ALL] * 5))
ok([R['pe0']['lags_report'][str(lag)][0]['nc']['n_src'] for lag in range(1, 10)] == [7, 7, 7, 6, 5, 4, 3, 2, 1], 'sources per lag')
# pooled rates with unequal denominators: hand-computed
fake = dict(fam={'bump0.3': {
    '1': dict(pos={'2': dict(lag=1, q={'nc': qblock(8, True)}, s={'nc': dict(sblock(10, .0, 0, 0), cen_sum=1., cen_n=4, rev=2, rev_robust=2, pairs=10)}),
                   '3': dict(lag=2, q={'nc': qblock(8, True)}, s={'nc': dict(sblock(10, .0, 0, 0), cen_sum=3., cen_n=6, rev=0, rev_robust=0, pairs=30)})}),
    '2': dict(pos={'3': dict(lag=1, q={'nc': qblock(8, True)}, s={'nc': dict(sblock(10, .0, 0, 0), cen_sum=0., cen_n=10, rev=1, rev_robust=1, pairs=20)})})}})
rt = Q.rates(*Q.pooled(fake, 'bump0.3', ('nc',)))
ok(abs(rt['cen'] - 4. / 20.) < 1e-15 and abs(rt['rev_rate'] - 3. / 60.) < 1e-15 and rt['n_src'] == 2, f'pooled rates {rt}')
rt = Q.rates(*Q.pooled(fake, 'bump0.3', ('nc',), lag=2))
ok(abs(rt['cen'] - .5) < 1e-15 and rt['n_src'] == 1, f'pooled rates at lag 2 {rt}')
# a missing F seed stops the readings
stops(lambda: Q.readings(rows_with([ALL] * 5)[1:]), 'a missing seed')

print(f'ALL PASS ({NPASS} checks)')
