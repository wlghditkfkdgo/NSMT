"""MODI 2026-12-11: CPU test of probe_ab.py without models. (1) the eraser of part (b) (probe_ab.Space): k = 0 is the identity,
constant features pass unchanged, the full-rank eraser leaves no cross-covariance with the targets (EPS -> tiny), the rank-k eraser
lowers the refitted R^2 more than random directions on a planted signal, directions are orthonormal; (2) the readings of (a) and (b)
on planted rows: shown / not shown / opposite at the thresholds, 10 / 12 and 8 / 12 counts, the (c) trigger flags, missing or
duplicate rows stop.
usage: python test_probe_ab.py"""
import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_ab as PA  # noqa: E402
import probe_recall as PR  # noqa: E402

fails = []; npass = 0


def check(name, cond, msg=''):
    global npass
    if cond:
        npass += 1
    else:
        fails.append(f'{name}: {msg}')
        print('FAIL', name, msg[:400])


# ---------------------------------------------------------------- (1) eraser
rng = np.random.default_rng(0)
S, N, D, P = 400, 12, 16, 8
tok = rng.standard_normal((S, N, P))
mix = rng.standard_normal((P, D)) * 0.5
st = rng.standard_normal((S, N, D)) * 0.3
st[:, 2:] += tok[:, :-2] @ mix                 # the state at t holds token t - 2 linearly
st[:, :, 5] = 1.25                             # a constant feature
sp = PA.Space(st)
check('constant feature excluded', sp.Dk == D - 1 and not sp.keep[5], str(sp.keep))
T0 = sp.T(np.zeros((sp.Dk, 0)))
check('k = 0 identity', np.allclose(sp.apply(st, T0), st), '')
U = sp.dirs_probe(tok, st, (2,), 8)
check('directions orthonormal', np.allclose(U.T @ U, np.eye(8), atol=1e-10), '')
T = sp.T(U)
X2 = sp.apply(st, T)
check('constant feature unchanged', np.allclose(X2[:, :, 5], 1.25), '')
Z = sp.z(X2[:, 2:]).reshape(-1, sp.Dk); Y = tok[:, :-2].reshape(-1, P)
cc = (Z - Z.mean(0)).T @ (Y - Y.mean(0)) / len(Z)
Z0 = sp.z(st[:, 2:]).reshape(-1, sp.Dk)
cc0 = (Z0 - Z0.mean(0)).T @ (Y - Y.mean(0)) / len(Z0)
check('full-rank eraser removes most cross-covariance', np.abs(cc).max() < 0.05 * np.abs(cc0).max(), f'{np.abs(cc).max()} vs {np.abs(cc0).max()}')
half = S // 2
r_before = PR.r2_probe(st[:half, 2:].reshape(-1, D), tok[:half, :-2].reshape(-1, P), st[half:, 2:].reshape(-1, D), tok[half:, :-2].reshape(-1, P))
r_probe = PR.r2_probe(X2[:half, 2:].reshape(-1, D), tok[:half, :-2].reshape(-1, P), X2[half:, 2:].reshape(-1, D), tok[half:, :-2].reshape(-1, P))
Xr = sp.apply(st, sp.T(sp.dirs_rand(8, 0)))
r_rand = PR.r2_probe(Xr[:half, 2:].reshape(-1, D), tok[:half, :-2].reshape(-1, P), Xr[half:, 2:].reshape(-1, D), tok[half:, :-2].reshape(-1, P))
check('probe eraser lowers R^2 more than random', r_probe < r_rand < r_before and r_probe < 0.1 * r_before, f'{r_before:.3f} {r_rand:.3f} {r_probe:.3f}')
check('share in (0, 1)', 0 < sp.share(st, T) < 1, str(sp.share(st, T)))
try:
    sp.dirs_probe(tok, st, (2,), 9)
    check('rank budget stop', False, 'no stop at k 9 > 8 targets')
except RuntimeError:
    check('rank budget stop', True)

# ---------------------------------------------------------------- (2) readings
KEYS = PA.KEYS
lags = [str(d) for d in PR.LAGS]


def rows_a(a1, a2):
    """a1 / a2: per-key values at every lag (F - init, init - initmem)."""
    out = []
    for i, (ds, pl, s) in enumerate(KEYS):
        r2 = {v: {} for v in ('F', 'Fmemoff', 'init', 'initmem', 'initraw', 'input')}
        for d in lags:
            r2['initmem'][d] = 0.2; r2['input'][d] = 0.2; r2['initraw'][d] = 0.3; r2['Fmemoff'][d] = 0.2
            r2['init'][d] = 0.2 + a2[i]; r2['F'][d] = r2['init'][d] + a1[i]
        out.append(dict(ds=ds, pl=pl, seed=s, r2=r2, sha='x', normal=0.4, init_mse=0.7, initraw_mse=0.7, init_state_sd=1., initraw_state_sd=0.1,
                        stored_maxdiff=0.))
    return out


res, clear = PA.readings_a(rows_a([0.07] * 10 + [-0.01, -0.01], [0.] * 12))
check('a1 shown 10/12', res['2']['a1_reading'] == 'shown' and res['2']['a2_reading'] == 'not shown' and clear, str(res['2']['a1_reading']))
res, clear = PA.readings_a(rows_a([0.07] * 9 + [-0.01] * 3, [0.] * 12))
check('a1 not shown 9/12', res['2']['a1_reading'] == 'not shown' and not clear, res['2']['a1_reading'])
res, clear = PA.readings_a(rows_a([0.] * 12, [0.0499] * 12))
check('a2 not shown below 0.05', res['2']['a2_reading'] == 'not shown' and not clear, res['2']['a2_reading'])
res, clear = PA.readings_a(rows_a([0.] * 12, [0.05] * 12))
check('a2 shown at 0.05', res['2']['a2_reading'] == 'shown' and clear, res['2']['a2_reading'])
res, clear = PA.readings_a(rows_a([-0.06] * 12, [0.] * 12))
check('a1 opposite', res['2']['a1_reading'] == 'opposite' and not clear, res['2']['a1_reading'])
rr = rows_a([0.] * 12, [0.] * 12)
for name, mut in (('missing row', lambda R: R.pop()), ('duplicate row', lambda R: R.__setitem__(0, copy.deepcopy(R[1])))):
    R = copy.deepcopy(rr); mut(R)
    try:
        PA.readings_a(R); check(f'(a) stop {name}', False, 'no stop')
    except RuntimeError:
        check(f'(a) stop {name}', True)


def rows_b(A8, R8):
    """A8 / R8: per-key relative MSE change for the probe and (all 5) random removals at k = 8; k = 4 / 16 copies."""
    out = []
    for i, (ds, pl, s) in enumerate(KEYS):
        kk = {}
        for k in PA.KS:
            o = {'probe': dict(mse=0.4 * (1 + A8[i]), mae=0.5 * (1 + A8[i]), share=0.3, r2_after={str(d): 0.0 for d in PA.MAIN})}
            if k <= 8:
                o['current'] = dict(mse=0.4, mae=0.5, share=0.2, r2_after={str(d): 0.1 for d in PA.MAIN})
            for r in range(PA.NRAND):
                o[f'rand{r}'] = dict(mse=0.4 * (1 + R8[i]), mae=0.5 * (1 + R8[i]), share=0.25, r2_after={str(d): 0.2 for d in PA.MAIN})
            kk[str(k)] = o
        out.append(dict(ds=ds, pl=pl, seed=s, normal=0.4, normal_mae=0.5, k=kk, r2_before={str(d): 0.3 for d in PA.MAIN}, sha='x'))
    return out


res, clear = PA.readings_b(rows_b([0.03] * 8 + [-0.005] * 4, [0.] * 12))
check('b1 shown 8/12', res['8']['mse']['reading'] == 'shown' and clear, f"{res['8']['mse']['reading']} {np.mean(res['8']['mse']['G'])}")
res, clear = PA.readings_b(rows_b([0.03] * 7 + [-0.005] * 5, [0.] * 12))
check('b1 not shown 7/12', res['8']['mse']['reading'] == 'not shown' and not clear, res['8']['mse']['reading'])
res, clear = PA.readings_b(rows_b([0.0] * 12, [0.0101] * 12))
check('b1 opposite', res['8']['mse']['reading'] == 'opposite' and clear, res['8']['mse']['reading'])
res, clear = PA.readings_b(rows_b([0.0099] * 12, [0.] * 12))
check('b1 below 1 % not shown', res['8']['mse']['reading'] == 'not shown' and not clear, res['8']['mse']['reading'])
check('k 16 without current', res['16']['mse']['current'] is None and res['16']['share_current'] is None, '')
check('G = A - Rn', abs(res['8']['mse']['G'][0] - 0.0099) < 1e-9, str(res['8']['mse']['G'][0]))
R = rows_b([0.] * 12, [0.] * 12); R.pop()
try:
    PA.readings_b(R); check('(b) stop missing row', False, 'no stop')
except RuntimeError:
    check('(b) stop missing row', True)
md = '\n'.join(PA.md_b(*PA.readings_b(rows_b([0.03] * 12, [0.] * 12))))
check('md_b renders', '| MSE | +3.00% | +0.00% | +3.00% (12/12) | shown |' in md, md[:800])
md = '\n'.join(PA.md_a(*PA.readings_a(rows_a([0.06] * 12, [0.] * 12)), rows_a([0.06] * 12, [0.] * 12)))
check('md_a renders', '| 2 | 0.2000 | 0.2600 |' in md and 'Clear result for the (c) trigger (a1 or a2 shown at d = 2): **yes**' in md, md[:1200])

# ---------------------------------------------------------------- (3) load_rows sha check (real stored RESULT rows; 12-11 fix)
import json as _json, tempfile  # noqa: E401
want_sha = {(ds, pl, sd): d.get('sha') for _, ds, pl, sd, d in PA.runs_f()}
check('stored F models carry two shas', len(set(want_sha.values())) == 2, str(set(want_sha.values())))
with tempfile.TemporaryDirectory() as td:
    PA.OUT['a'] = td
    open(os.path.join(td, 'shard0of1.jsonl'), 'w').write('\n'.join(_json.dumps(dict(ds=k[0], pl=k[1], seed=k[2], sha=v)) for k, v in want_sha.items()) + '\n')
    try:
        check('load_rows accepts per-run shas', len(PA.load_rows('a')) == 12)
    except RuntimeError as e:
        check('load_rows accepts per-run shas', False, str(e))
    k0 = next(iter(want_sha))
    bad = dict(want_sha); bad[k0] = 'zzz9999'
    open(os.path.join(td, 'shard0of1.jsonl'), 'w').write('\n'.join(_json.dumps(dict(ds=k[0], pl=k[1], seed=k[2], sha=v)) for k, v in bad.items()) + '\n')
    try:
        PA.load_rows('a'); check('load_rows stops on a wrong sha', False, 'no stop')
    except RuntimeError:
        check('load_rows stops on a wrong sha', True)

print(f'{npass} passed, {len(fails)} failed')
print('ALL PASS' if not fails else 'FAIL')
sys.exit(1 if fails else 0)
