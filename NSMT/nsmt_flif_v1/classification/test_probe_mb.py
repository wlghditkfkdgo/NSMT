"""MODI 2026-12-11: CPU test of probe_mb.py without models (run with CUDA_VISIBLE_DEVICES= so that everything stays on the CPU).
(1) the torch ridge = probe_recall.r2_probe (also with a constant feature); (2) the per-position probe ignores what the token
position alone explains while the pooled probe scores on it; (3) the eraser space SpacePos = probe_ab.Space built at every single token position
(whitening, eraser map, probe directions, removed share), k = 0 is the identity, every removal keeps the per-position mean state
and leaves the positions 0 and 1 untouched; (4) on a planted signal the probe removal lowers the refitted per-position R^2 more than random directions; (5) variance
matching reaches the target share; (6) the readings: thresholds, 3 / 3 and 2 / 3 counts, the memory horizon, missing / duplicate
rows stop.
usage: CUDA_VISIBLE_DEVICES= python test_probe_mb.py"""
import copy
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_mb as PM  # noqa: E402
import probe_ab as PA  # noqa: E402
import probe_recall as PR  # noqa: E402

fails = []; npass = 0


def check(name, cond, msg=''):
    global npass
    if cond:
        npass += 1
    else:
        fails.append(f'{name}: {msg}')
        print('FAIL', name, str(msg)[:400])


check('cpu', PM.DEV == 'cpu', PM.DEV)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- (1) ridge = probe_recall.r2_probe
Xf, Xt = rng.standard_normal((500, 12)), rng.standard_normal((300, 12))
Wt = rng.standard_normal((12, 5))
Yf, Yt = Xf @ Wt + 0.5 * rng.standard_normal((500, 5)), Xt @ Wt + 0.5 * rng.standard_normal((300, 5))
Xf[:, 3] = 2.5; Xt[:, 3] = 2.5
e, s = PM.ridge_sse(Xf, Yf, Xt, Yt)
ref = PR.r2_probe(Xf.copy(), Yf.copy(), Xt.copy(), Yt.copy())
check('ridge = r2_probe', abs((1 - e / s) - ref) < 1e-10, f'{1 - e / s} vs {ref}')

# ---------------------------------------------------------------- (2) per-position vs pooled
S, N, P, D = 600, 8, 4, 10
posmean = 3. * rng.standard_normal((N, P))
tok = posmean[None] + 0.3 * rng.standard_normal((2 * S, N, P))              # tokens: position mean + beat noise
poscode = rng.standard_normal((N, D))
st = poscode[None] + 0.3 * rng.standard_normal((2 * S, N, D))               # state: knows only its position
tf_, tt_, ff_, ft_ = tok[:S], tok[S:], st[:S], st[S:]
pp = PM.pp_r2(tf_, ff_, tt_, ft_, (2,))['2']
po = PM.pooled_r2(tf_, ff_, tt_, ft_, (2,))['2']
check('position only: per-position R2 ~ 0', abs(pp) < 0.03, pp)
check('position only: pooled R2 high', po > 0.5, po)
po_ref = PR.r2_probe(ff_[:, 2:].reshape(-1, D).copy(), tf_[:, :N - 2].reshape(-1, P).copy(), ft_[:, 2:].reshape(-1, D).copy(),
                     tt_[:, :N - 2].reshape(-1, P).copy())
check('pooled = r2_probe', abs(po - po_ref) < 1e-10, f'{po} vs {po_ref}')
mix = 0.5 * rng.standard_normal((P, D))
st2 = st.copy()
st2[:, 2:] += (tok[:, :-2] - posmean[None, :-2]) @ mix                       # the state at t also holds the beat's token t - 2
ffp, ftp = st2[:S], st2[S:]
pp2 = PM.pp_r2(tf_, ffp, tt_, ftp, (2, 3))
check('planted lag 2: per-position R2 high', pp2['2'] > 0.5, pp2)
check('planted lag 2: lag 3 ~ 0', abs(pp2['3']) < 0.05, pp2)
try:
    PM.pp_r2(tf_, ff_, tt_, ft_, (N,))
    check('lag >= N refused', False, 'no error')
except RuntimeError:
    check('lag >= N refused', True)

# ---------------------------------------------------------------- (3) SpacePos = probe_ab.Space at every single position
ffp[:, :, 7] = 1.25; ftp[:, :, 7] = 1.25                                     # a constant feature
sp = PM.SpacePos(ffp)
mu_t = ffp.mean(0)
tn = lambda x: x.cpu().numpy()   # noqa: E731
check('constant feature excluded', sp.n_const == 1 and all(q['Dk'] == D - 1 and not bool(q['keep'][7]) for q in sp.pos))
Us = sp.dirs_probe(tf_, ffp, (2,), 3)
check('positions 0, 1 untouched', Us[0] is None and Us[1] is None and all(u is not None and u.shape == (D - 1, 3) for u in Us[2:]))
T = sp.T(Us)
check('identity maps below the first position', np.allclose(tn(T[0]), np.eye(D)) and np.allclose(tn(T[1]), np.eye(D)))
ok_w = ok_u = ok_t = ok_r = True
sh_ref_num = sh_ref_den = 0.
for t in range(2, N):
    ref = PA.Space(ffp[:, t:t + 1])                                          # one position: pooled statistics = that position's
    ok_w &= np.allclose(tn(sp.pos[t]['Wh']), ref.Wh, atol=1e-9) and np.allclose(tn(sp.pos[t]['Whi']), ref.Whi, atol=1e-9)
    Ur = ref.dirs_probe(tf_[:, t - 2:t - 1], ffp[:, t:t + 1], (0,), 3)       # the token t - 2 as a lag-0 target of the 1-position array
    ok_u &= np.allclose(tn(Us[t] @ Us[t].T), Ur @ Ur.T, atol=1e-8)
    Tr = ref.T(tn(Us[t]))
    ok_t &= np.allclose(tn(T[t]), Tr, atol=1e-9)
    Rr = ref.dirs_rand(3, 5)
    Zr = ref.z(ffp[:, t]); Zpr = ref.z(ref.apply(ffp[:, t], Tr))
    sh_ref_num += ((Zr - Zpr) ** 2).sum(); sh_ref_den += ((Zr - Zr.mean(0)) ** 2).sum()
for t in range(2):
    Zr = PA.Space(ffp[:, t:t + 1]).z(ffp[:, t]); sh_ref_den += ((Zr - Zr.mean(0)) ** 2).sum()
check('whitening = Space (per position)', ok_w)
check('probe directions = Space (same subspace, per position)', ok_u)
check('eraser map = Space (per position)', ok_t)
check('share = Space (all positions)', abs(sp.share(ffp, T) - sh_ref_num / sh_ref_den) < 1e-9, f'{sp.share(ffp, T)} vs {sh_ref_num / sh_ref_den}')
check('directions orthonormal', PM.orthonormal(Us))
T0 = sp.T([None] * N)
check('k = 0 is the identity', np.allclose(tn(T0), np.eye(D)[None].repeat(N, 0), atol=1e-12) and np.allclose(tn(sp.apply(ffp, T0)), ffp, atol=1e-12))
ap = tn(sp.apply(ffp, T))
check('removal keeps the per-position mean state', np.allclose(ap.mean(0), mu_t, atol=1e-10), np.abs(ap.mean(0) - mu_t).max())
check('removal keeps the constant feature', np.allclose(ap[:, :, 7], 1.25, atol=1e-12))
check('removal leaves positions 0, 1 unchanged', np.allclose(ap[:, :2], ffp[:, :2], atol=1e-12, rtol=0))
Ri = sp.dirs_rand(Us, 0)
check('random directions: same count per position, orthonormal', PM.orthonormal(Ri) and all((a is None) == (b_ is None) and (a is None or a.shape == b_.shape) for a, b_ in zip(Ri, Us)))
check('random directions differ between positions and repeats', not np.allclose(tn(Ri[2]), tn(Ri[3])) and not np.allclose(tn(Ri[2]), tn(sp.dirs_rand(Us, 1)[2])))
check('random directions reproducible', np.array_equal(tn(Ri[4]), tn(sp.dirs_rand(Us, 0)[4])))
kk = sp.dirs_probe(tf_, ffp, (2, 3, 4), 100)
check('k_t = min(k, target values at t)', [0 if u is None else u.shape[1] for u in kk] == [0, 0] + [min(D - 1, P * min(3, t - 1)) for t in range(2, N)],
      [0 if u is None else u.shape[1] for u in kk])
try:
    sp.T([Us[2]] + [None] * (N - 1))
    check('touching position 0 refused', False, 'no error')
except RuntimeError:
    check('touching position 0 refused', True)

# ---------------------------------------------------------------- (4) planted signal: probe removal vs random
before = PM.pp_r2(tf_, ffp, tt_, ftp, (2,))['2']
Up = sp.dirs_probe(tf_, ffp, (2,), P)
Tp = sp.T(Up)
after = PM.pp_r2(tf_, sp.apply(ffp, Tp), tt_, sp.apply(ftp, Tp), (2,))['2']
rnd = np.mean([PM.pp_r2(tf_, sp.apply(ffp, sp.T(sp.dirs_rand(Up, r))), tt_, sp.apply(ftp, sp.T(sp.dirs_rand(Up, r))), (2,))['2'] for r in range(3)])
check('probe removal erases the planted past', after < 0.05 and before > 0.5, f'{before} -> {after}')
check('random removal erases less', rnd > after + 0.2, f'random {rnd}, probe {after}')

# ---------------------------------------------------------------- (5) variance matching
share_p = sp.share(ffp, Tp)
g, got, iso = sp.gamma_for(ffp, Up, share_p)
check('variance matching reaches the target', abs(got / share_p - 1) < PM.VM_TOL, f'{got} vs {share_p} (gamma {g})')
check('gamma 0 = isotropic', abs(iso - np.mean([sp.share(ffp, sp.T(sp.dirs_rand(Up, r))) for r in range(PM.NRAND)])) < 1e-12)
check('matched share differs from isotropic in the right direction', (g > 0) == (share_p > iso), f'gamma {g}, probe {share_p}, iso {iso}')
try:
    sp.gamma_for(ffp, Up, 2.0)
    check('unreachable share refused', False, 'no error')
except RuntimeError:
    check('unreachable share refused', True)

# ---------------------------------------------------------------- (6) readings
check('rule_r2 shown', PM.rule_r2([0.05, 0.06, 0.04]) == 'shown')
check('rule_r2 mean below', PM.rule_r2([0.049, 0.05, 0.05]) == 'not shown')
check('rule_r2 needs 3 / 3', PM.rule_r2([0.3, 0.3, -0.001]) == 'not shown')
check('rule_f1 shown', PM.rule_f1([0.8, 0.9, -0.2]) == 'shown')
check('rule_f1 threshold', PM.rule_f1([0.5, 0.5, 0.49]) == 'not shown')
check('rule_f1 needs 2 / 3', PM.rule_f1([3.0, -0.1, -0.1]) == 'not shown')
check('rule_f1 opposite', PM.rule_f1([-0.8, -0.9, 0.2]) == 'opposite')
try:
    PM.rule_r2([0.1, 0.1])
    check('rule needs 3 seeds', False, 'no error')
except RuntimeError:
    check('rule needs 3 seeds', True)


def prow(model, seed, vals):
    r = dict(part='p', model=model, seed=seed, sha='x', r2={}, pooled={})
    for grp in ('r2', 'pooled'):
        for v, f in vals.items():
            r[grp][v] = {str(d): f(d) for d in PM.LAGS}
    if model == 'F':
        r['memoff_drop'] = 1.0
    return r


def mk(fF, fM):
    rows = []
    for s_ in PM.SEEDS:
        rows.append(prow('F', s_, dict(F=fF, Fmemoff=lambda d: 0.1, init=lambda d: fF(d) - 0.01, initmem=lambda d: 0.1, initraw=lambda d: 0.2,
                                       input=lambda d: 0.1)))
        rows.append(prow('M', s_, dict(M=fM, input=lambda d: 0.1)))
    return rows


rows = mk(lambda d: 0.6 if d <= 4 else 0.12, lambda d: 0.1)
res = PM.readings_p(rows)
check('horizon stops at the first lag not shown', res['r2']['horizon'] == 4, res['r2']['horizon'])
check('c1 shown at 2', res['r2']['lags']['2']['c1_reading'] == 'shown')
check('c3 not shown (training adds 0.01)', res['r2']['lags']['2']['c3_reading'] == 'not shown')
check('c4 shown', res['r2']['lags']['2']['c4_reading'] == 'shown')
check('memoff relies', res['memoff']['reading'] == 'relies')
res0 = PM.readings_p(mk(lambda d: 0.12, lambda d: 0.1))
check('horizon 0 when not shown at lag 2', res0['r2']['horizon'] == 0)
bad = copy.deepcopy(rows); bad.pop()
try:
    PM.readings_p(bad)
    check('missing row stops', False, 'no error')
except RuntimeError:
    check('missing row stops', True)
bad = copy.deepcopy(rows); bad[1]['r2']['input']['2'] = 0.2
try:
    PM.readings_p(bad)
    check('input probe mismatch stops', False, 'no error')
except RuntimeError:
    check('input probe mismatch stops', True)


def brow(seed, dp, dvm, diso):
    o = {}
    for k in PM.KS:
        e = {'probe': dict(drop=dp, share=0.4, r2_after={str(d): 0.0 for d in PM.MAIN}),
             'current': dict(drop=0.3, share=0.3, r2_after={str(d): 0.1 for d in PM.MAIN}), 'gamma': 1.0, 'k_t': [0, 0] + [k] * 9}
        for r in range(PM.NRAND):
            e[f'vm{r}'] = dict(drop=dvm, share=0.4, r2_after={str(d): 0.3 for d in PM.MAIN})
            e[f'iso{r}'] = dict(drop=diso, share=0.1, r2_after={str(d): 0.4 for d in PM.MAIN})
        o[str(k)] = e
    return dict(part='b', model='F', seed=seed, sha='x', r2_before={str(d): 0.5 for d in PM.MAIN}, k=o)


rb = PM.readings_b([brow(s_, 2.0, 1.2, 0.2) for s_ in PM.SEEDS])
check('b: G = probe - vm', abs(np.mean(rb[str(PM.KMAIN)]['G']) - 0.8) < 1e-12 and rb[str(PM.KMAIN)]['reading'] == 'shown')
check('b: Giso reported', abs(np.mean(rb[str(PM.KMAIN)]['Giso']) - 1.8) < 1e-12)
rb = PM.readings_b([brow(s_, 1.0, 1.2, 0.2) for s_ in PM.SEEDS])
check('b: not shown below the threshold', rb[str(PM.KMAIN)]['reading'] == 'not shown' and rb[str(PM.KMAIN)]['reading_iso'] == 'shown')
rb = PM.readings_b([brow(s_, 0.2, 1.2, 0.2) for s_ in PM.SEEDS])
check('b: opposite', rb[str(PM.KMAIN)]['reading'] == 'opposite')
try:
    PM.readings_b([brow(42, 1, 1, 1), brow(7, 1, 1, 1)])
    check('b: missing seed stops', False, 'no error')
except RuntimeError:
    check('b: missing seed stops', True)

rr = PM.runs()
check('runs: F and M x 3 seeds in order', [(m_, s_) for m_, s_, _ in rr] == [(m_, s_) for m_ in ('F', 'M') for s_ in PM.SEEDS], [(m_, s_) for m_, s_, _ in rr])
check('runs: conditions', all(d['cond'] == PM.SUITES[m_][1] for m_, _, d in rr))

print(f'{npass} passed, {len(fails)} failed')
sys.exit(1 if fails else 0)
