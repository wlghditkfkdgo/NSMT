"""Report-side recomputation for 'pop LIF neuron 수학적 검증과 contribution' (2026-11-28).
Linear, subthreshold, no spikes / reset. Euler members v_k <- v_k + (I - v_k)/tau_k, read AFTER the
update (soma reads u(n+1)), so member kernel h_k[d] = (1/tau_k)(1-1/tau_k)^d, d = 0, 1, ...
numpy only."""
import numpy as np
np.set_printoptions(precision=4, suppress=True)
TAU = np.array([4., 8., 16., 32.]); Q = 1 - 1 / TAU
W = {'init 0.5': [0.5] * 4, 'emb (trained)': [0.52, 0.51, 0.50, 0.49],
     'Neo1 (trained)': [0.40, 0.42, 0.42, 0.43], 'Neo2 (trained)': [0.57, 0.62, 0.64, 0.65]}

def member(d):  # [len(d), K]
    return (1 / TAU)[None] * Q[None] ** d[:, None]

print('== 1. DC gain sum w, per-member share of the l1 mass inside a window of N tokens')
for name, w in W.items():
    w = np.array(w)
    print(f'{name:15s} sum w = {w.sum():.3f}', end='  |  ')
    for N in (11, 24):
        m = w * (1 - Q ** N)            # mass of member k inside lags 0..N-1
        print(f'N={N}: in-window gain {m.sum():.3f}, shares {m / m.sum()}', end='  ')
    print()

print('\n== 2. normalised member-mixture kernel h(d)/h(0) (no soma) vs implemented f-LIF closed loop (from soe_fit_out)')
d = np.arange(0, 40)
for name in ('init 0.5', 'Neo2 (trained)'):
    h = member(d) @ np.array(W[name])
    print(f'{name:15s} lag 10: {h[10] / h[0]:.4f}  lag 23: {h[23] / h[0]:.4f}')
print('f-LIF g(0.5, tau 2) lag 10: 0.0185 (g10/g0 = 1.043e-2/0.5642), lag 23: 0.0068  [soe_fit_out.txt (A)]')

print('\n== 3. whole subthreshold kernel with the tau_s = 2 soma, init 0.5: peak lag and value')
L = 200; dd = np.arange(L)
hm = member(dd) @ np.array(W['init 0.5'])
soma = 0.5 * 0.5 ** dd                  # V <- V + (a - V)/2, reads a at the same step
hs = np.convolve(hm, soma)[:L]
print('first 6 lags', hs[:6], ' argmax', hs.argmax(), ' h(10)/max', hs[10] / hs.max(), ' h(23)/max', hs[23] / hs.max(),
      ' total gain', hs.sum() + (hm[L:].sum() if False else 0))

print('\n== 4. Gram conditioning of the 4 member kernels over N lags (unit-normalised columns)')
for N in (11, 16, 21, 24, 64):
    A = member(np.arange(N)); A = A / np.linalg.norm(A, axis=0)
    s = np.linalg.svd(A, compute_uv=False)
    cos = A[:, 2] @ A[:, 3]
    print(f'N={N:3d}: sv/sv0 = {s / s[0]}, cond = {s[0] / s[-1]:8.1f}, cos(tau16, tau32) = {cos:.4f}')

print('\n== 5. implied power-law exponent from w_k ~ tau_k^(1-beta) (trapezoidal rule in log-rate)')
for name, w in W.items():
    slope = np.polyfit(np.log(TAU), np.log(np.array(w)), 1)[0]
    print(f'{name:15s} slope d log w / d log tau = {slope:+.3f} -> beta = {1 - slope:.2f}')

print('\n== 6. step response of the member mixture (Prop-1 analogue): a(t)/I = sum_k w_k (1 - q_k^(t+1))')
for N in (1, 4, 11, 24, 96):
    print(f't+1={N:3d}: init 0.5 -> {np.sum(0.5 * (1 - Q ** N)):.3f} of DC gain 2.0')

print('\n== 7. retention q_k^n of a past input after n tokens')
for n in (10, 11, 23, 24, 32, 96):
    print(f'n={n:3d}:', Q ** n)
