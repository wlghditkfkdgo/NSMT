"""How well can the pop LIF member kernel (K=4 Euler LIF branches, tau 4/8/16/32, + optional LIF soma tau_s=2)
reproduce the f-LIF kernels (spikeDE 'pred' scheme, h=1) over short horizons N?  Pure numpy/scipy, no torch."""
import numpy as np
from math import gamma, lgamma
from scipy.optimize import nnls, least_squares
from scipy.special import loggamma, gammainc, gammaincc

np.set_printoptions(precision=4, suppress=False, linewidth=160)

def b_pred(alpha, L, h=1.):
    d = np.arange(L, dtype=float)
    return h**alpha * ((d + 1)**alpha - d**alpha) / gamma(alpha + 1)

def flif_impulse(alpha, tau, L, h=1.):
    """subthreshold f-LIF (no spike/reset): v_{k+1} = sum_{j<=k} b_{k-j} F_j, F_j = (I_j - v_j)/tau, I = delta_0.
    returns g_d = v_{d+1}, the response at lag d (same alignment as an Euler LIF v_{t+1} vs I_t)."""
    b = b_pred(alpha, L + 1, h)
    v = np.zeros(L + 1); F = np.zeros(L + 1)
    for k in range(L):
        I = 1. if k == 0 else 0.
        F[k] = (I - v[k]) / tau
        v[k + 1] = np.dot(b[:k + 1][::-1], F[:k + 1])
    return v[1:]

def lif_kernel(tau, L):
    d = np.arange(L, dtype=float)
    return (1. / tau) * (1. - 1. / tau)**d

def basis(taus, L, tau_s=None):
    B = np.stack([lif_kernel(t, L) for t in taus], 1)
    if tau_s is not None:
        s = lif_kernel(tau_s, L)
        B = np.stack([np.convolve(s, B[:, k])[:L] for k in range(B.shape[1])], 1)
    return B

def fit(B, y, nonneg):
    if nonneg:
        w, _ = nnls(B, y)
    else:
        w, *_ = np.linalg.lstsq(B, y, rcond=None)
    r = B @ w - y
    return w, np.linalg.norm(r) / np.linalg.norm(y), np.abs(r).max() / np.abs(y).max(), np.abs(r / y).max()

def best_free_rates(y, K, L, tau_s=None, starts=20, seed=0):
    """K positive exponentials with free decay factors q_k in (0,1), NNLS weights inside: best relative L2 error."""
    rng = np.random.default_rng(seed); best = (np.inf, None)
    def B_of(z):
        q = 1. / (1. + np.exp(-z))                       # q in (0,1)
        Bq = np.stack([q_**np.arange(L) for q_ in q], 1)
        if tau_s is not None:
            s = lif_kernel(tau_s, L)
            Bq = np.stack([np.convolve(s, Bq[:, k])[:L] for k in range(K)], 1)
        return Bq, q
    def res(z):
        Bq, _ = B_of(z); w, _ = nnls(Bq, y); return (Bq @ w - y) / np.linalg.norm(y)
    for _ in range(starts):
        z0 = rng.normal(1.5, 2., K)
        try:
            sol = least_squares(res, z0, method='lm' if K <= L else 'trf', max_nfev=4000)
        except Exception:
            continue
        e = np.linalg.norm(res(sol.x))
        if e < best[0]:
            best = (e, B_of(sol.x)[1])
    return best

TAUS = [4., 8., 16., 32.]
print("== (A) f-LIF kernels (alpha, tau=2, h=1), first values and sums")
for a in (0.3, 0.5, 0.7, 1.0):
    b = b_pred(a, 2000); g = flif_impulse(a, 2., 2000)
    print(f"alpha={a}: b[0:4]={b[:4]}, b[23]/b[0]={b[23]/b[0]:.4f}; g[0:4]={g[:4]}, g[10]={g[10]:.3e}, g[23]={g[23]:.3e}, "
          f"sum g (2000 lags)={g.sum():.4f}, g[23]/g[0]={g[23]/g[0]:.4e}")
# large-lag tail exponent of g
for a in (0.3, 0.5, 0.7):
    g = flif_impulse(a, 2., 4000)
    sl = np.polyfit(np.log(np.arange(1000, 4000)), np.log(g[1000:4000]), 1)[0]
    print(f"  alpha={a}: fitted tail slope of log g vs log d on [1000,4000) = {sl:.3f} (theory -alpha-1 = {-a-1:.2f})")

print("\n== (B) fit with the pop LIF member basis tau=4,8,16,32 (and with soma tau_s=2 convolved)")
for target in ('b_pred', 'flif_g'):
    for a in (0.3, 0.5, 0.7):
        for L in (11, 16, 24):
            y = b_pred(a, L) if target == 'b_pred' else flif_impulse(a, 2., L)
            for tau_s in (None, 2.):
                B = basis(TAUS, L, tau_s)
                out = []
                for nn in (False, True):
                    w, e2, einf, erel = fit(B, y, nn)
                    out.append(f"{'NNLS' if nn else 'LS  '} relL2={e2:.3e} maxabs/max={einf:.3e} w={w}")
                print(f"{target} a={a} N={L} soma={'none' if tau_s is None else tau_s}: " + " | ".join(out))

print("\n== (C) best K-term positive SOE with FREE rates (NNLS weights), relative L2 error, target f-LIF g (tau=2), alpha=0.5")
for L in (11, 24):
    y = flif_impulse(0.5, 2., L)
    for K in (1, 2, 3, 4, 6):
        e, q = best_free_rates(y, K, L)
        taus = None if q is None else np.sort(1. / (1. - q))
        print(f"N={L} K={K}: best relL2={e:.3e}  equivalent taus={taus}")
    yb = b_pred(0.5, L)
    for K in (2, 4):
        e, q = best_free_rates(yb, K, L)
        print(f"  [b_pred target] N={L} K={K}: best relL2={e:.3e} taus={None if q is None else np.sort(1./(1.-q))}")

print("\n== (D) fixed geometric ratio-2 grids: effect of adding faster / slower members (target g, alpha=0.5, LS / NNLS, no soma)")
grids = {'4..32 (ours)': [4, 8, 16, 32], '1..32': [1, 2, 4, 8, 16, 32], '2..32': [2, 4, 8, 16, 32], '4..128': [4, 8, 16, 32, 64, 128],
         '1,4,16,64 (ratio 4)': [1, 4, 16, 64], '1..8 (K=4)': [1, 2, 4, 8], '1.5,3,6,12': [1.5, 3, 6, 12]}
for L in (11, 24):
    y = flif_impulse(0.5, 2., L); yb = b_pred(0.5, L)
    for name, tg in grids.items():
        B = basis([float(t) for t in tg], L)
        r = [fit(B, y, nn)[1] for nn in (False, True)] + [fit(B, yb, nn)[1] for nn in (False, True)]
        print(f"N={L} grid {name:22s}: g LS {r[0]:.3e} NNLS {r[1]:.3e} | b_pred LS {r[2]:.3e} NNLS {r[3]:.3e}")

print("\n== (E) continuous-time theory for a geometric grid (McLean 2017 Thm 1): relative discretization error amplitude 2R(1/h)")
for beta in (0.3, 0.5, 0.7, 1.5):
    for ratio in (np.sqrt(2.), 2., 4.):
        hh = np.log(ratio)
        R = np.exp(np.real(loggamma(beta + 2j * np.pi / hh)) - lgamma(beta))
        print(f"beta={beta} ratio={ratio:.3f} (h={hh:.3f}): 2R(1/h) = {2*R:.3e}")

print("\n== (F) share of t^-beta carried by rates outside [a_min, a_max] (continuous; regularized incomplete gamma)")
amin = -np.log(1 - 1/32.); amax = -np.log(1 - 1/4.)
print(f"a_min={amin:.4f} (tau 32), a_max={amax:.4f} (tau 4)")
for beta in (0.5, 1.5):
    for t in (1, 2, 4, 8, 11, 16, 24):
        print(f"beta={beta} t={t}: slow share P(beta,t a_min)={gammainc(beta, t*amin):.3f}, fast share Q(beta,t a_max)={gammaincc(beta, t*amax):.3f}")

print("\n== (G) gradient / memory decay over the horizon")
for L in (11, 16, 24):
    print(f"N={L}: (1-1/32)^N={(1-1/32)**L:.3f}, (1-1/4)^N={(0.75)**L:.4f}, f-LIF b_pred(0.5)[N-1]/b[0]={b_pred(0.5, L)[-1]/b_pred(0.5, L)[0]:.3f}, "
          f"f-LIF g(0.5)[N-1]/g[0]={flif_impulse(0.5, 2., L)[-1]/flif_impulse(0.5, 2., L)[0]:.4f}")
